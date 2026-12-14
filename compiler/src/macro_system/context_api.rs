//! Context API for Haxe Macro System
//!
//! Implements `haxe.macro.Context` methods that bridge macro execution
//! with the compiler's internal state (SymbolTable, TypeTable, ScopeTree, etc.).
//!
//! The `MacroContext` struct holds the current expansion context and provides
//! methods that macros can call during evaluation.

use super::errors::{MacroDiagnostic, MacroError, MacroSeverity};
use super::value::{MacroValue, ObjectFields};
use crate::tast::{SourceLocation, SymbolId, SymbolTable, TypeId, TypeTable};
use parser::HaxeFile;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

/// The expansion context available to macro functions.
///
/// Holds references to compiler state and tracks the current expansion
/// point (which class, which method, what position, etc.).
/// Typing services a macro body may call, answered by the live typer.
///
/// Macro expansion runs on the raw AST, before any typing exists, so a macro
/// that asks for a type (`Context.typeof`, `typeExpr`, …) cannot be answered
/// there. Such calls are DEFERRED: the call site is left in the AST and
/// re-expanded during lowering, where `AstLowering` implements this trait and
/// can type an expression in the scope the call sits in.
pub trait MacroTyper {
    /// Type `expr` in the scope enclosing the macro call. The typed result is
    /// discarded; only the type survives. An failure returns the message the
    /// typer would have reported.
    fn type_expr_in_scope(&mut self, expr: &parser::Expr) -> Result<TypeId, String>;
    /// `haxe.macro.TypeTools.toString` — the source-level spelling ("Null<Int>").
    fn type_display(&mut self, id: TypeId) -> String;
    /// `Std.string` on a `haxe.macro.Type` value — the constructor-shaped form.
    /// Only self-consistency is load-bearing (tests compare two of these), so
    /// it may share an implementation with `type_display`.
    fn type_std_string(&mut self, id: TypeId) -> String;

    /// `Context.getType` — resolve a dotted or bare type name in the scope of
    /// the module being lowered (private module types included).
    fn resolve_type_by_name(&mut self, name: &str) -> Result<TypeId, String>;

    fn module_for_unresolved_type(&mut self, _name: &str) -> Option<String> {
        None
    }

    /// Make a pending `Context.defineType` declaration visible to type queries.
    fn resolve_defined_type(&mut self, definition: &DefinedType) -> Result<TypeId, String> {
        self.resolve_type_by_name(&definition.qualified_name())
    }

    /// `Context.makeMonomorph` — a fresh, unbound type variable. Each call
    /// must return a DISTINCT id; bindings are the context's to keep.
    fn fresh_monomorph(&mut self) -> TypeId;

    /// `Context.unify` — may bind monomorphs from `monomorphs` into
    /// `bindings`. True when the two types unify under those bindings.
    fn unify_types(
        &mut self,
        a: TypeId,
        b: TypeId,
        monomorphs: &std::collections::BTreeSet<TypeId>,
        bindings: &mut BTreeMap<TypeId, TypeId>,
    ) -> bool;

    /// The `haxe.macro.Type` constructor a type value presents as when a
    /// macro pattern-matches it: the variant name plus its positional
    /// payload. The def-shaped payload slot carries the type's own id as the
    /// handle — enough for the round trip `case TType(td, _)` then
    /// `TType(td, [args])`.
    fn type_adt_view(&mut self, id: TypeId) -> Option<(String, Vec<super::value::MacroValue>)>;

    /// The definition behind a macro type constructor's `Ref` payload.
    fn type_ref_view(&mut self, id: TypeId) -> Option<MacroValue>;

    /// Follow typedefs and monomorphs, optionally following abstract storage.
    fn follow_type(&mut self, id: TypeId, once: bool, abstracts: bool) -> TypeId;

    /// The types a typedef declared as a structure extension (`{>A, >B,}`)
    /// or intersection (`A & B`) is built from, found along `id`'s typedef
    /// chain.
    fn extension_types(&mut self, _id: TypeId) -> Option<Vec<TypeId>> {
        None
    }

    /// Substitute the declared parameters of a macro type definition.
    fn apply_type_parameters(&mut self, id: TypeId, params: &[TypeId], args: &[TypeId]) -> TypeId;

    /// Direct children visited by `TypeTools.map`, in constructor order.
    fn type_children(&mut self, id: TypeId) -> Vec<TypeId>;

    /// Rebuild a type with mapped children, preserving its declaration data.
    fn rebuild_type(&mut self, id: TypeId, children: &[TypeId]) -> TypeId;

    fn function_type(
        &mut self,
        _arguments: Vec<(String, bool, TypeId)>,
        _return_type: TypeId,
    ) -> Option<TypeId> {
        None
    }

    /// Rebuild a typedef instance from its handle and fresh arguments —
    /// the reconstruction half of the round trip above.
    fn instantiate_alias(&mut self, def: TypeId, args: Vec<TypeId>) -> Option<TypeId>;

    /// How `receiver.name` is accessed: whether the receiver is a class
    /// (else a structure) and whether the field is a method.
    fn field_access_kind(&mut self, _receiver: TypeId, _name: &str) -> Option<(bool, bool)> {
        None
    }

    fn enum_constructor_access(
        &mut self,
        _expression: &parser::Expr,
    ) -> Option<(TypeId, MacroValue)> {
        None
    }

    /// The type `receiver.name` is read through when the receiver is a
    /// `@:forward` abstract that does not declare `name`: its underlying type.
    fn forwarded_receiver(&mut self, _receiver: TypeId, _name: &str) -> Option<TypeId> {
        None
    }

    /// `Context.getExpectedType` — the type the macro call's position
    /// expects, or None where it expects none.
    fn expected_type(&mut self) -> Option<TypeId> {
        None
    }

    /// `Context.withImports` — bring `imports` and `usings` (as written after
    /// `import`/`using`) into scope until the matching `exit_imports`, which
    /// is handed the returned token.
    fn enter_imports(&mut self, _imports: &[String], _usings: &[String]) -> [usize; 2] {
        [0; 2]
    }

    fn exit_imports(&mut self, _token: [usize; 2]) {}
}

/// A scoped, non-owning handle to the live typer.
///
/// The interpreter owns its `MacroContext`, so the borrowed typer cannot be a
/// reference field. `expand_deferred_call` installs the pointer for exactly
/// one call and clears it before returning; the same discipline
/// `SymbolTableRef` above relies on.
#[derive(Clone, Copy)]
pub struct TyperRef {
    ptr: *mut (dyn MacroTyper + 'static),
}

impl TyperRef {
    /// # Safety
    /// The typer must outlive every dispatch made while this ref is installed.
    /// The lifetime is erased here for storage; the install/clear pairing in
    /// `expand_deferred_call` is what makes that sound.
    pub unsafe fn new(typer: &mut (dyn MacroTyper + '_)) -> Self {
        unsafe {
            let ptr: *mut (dyn MacroTyper + '_) = typer;
            Self {
                ptr: std::mem::transmute::<
                    *mut (dyn MacroTyper + '_),
                    *mut (dyn MacroTyper + 'static),
                >(ptr),
            }
        }
    }

    fn get(&mut self) -> &mut dyn MacroTyper {
        unsafe { &mut *self.ptr }
    }
}

pub struct MacroContext {
    /// Live typer, installed only for the span of a deferred re-expansion.
    typer: Option<TyperRef>,
    /// Monomorphs handed out by `makeMonomorph` during the current deferred
    /// call, and what `unify` bound them to. Cleared with the typer.
    monomorphs: std::collections::BTreeSet<TypeId>,
    mono_bindings: BTreeMap<TypeId, TypeId>,
    /// Structures `follow` reached through a structure extension or
    /// intersection, with the types it extends: their `AExtend` status.
    anon_extends: BTreeMap<TypeId, Vec<TypeId>>,
    // --- Compiler state references ---
    /// Symbol table for resolving names and looking up symbols
    symbol_table: Option<SymbolTableRef>,

    /// Type table for resolving and creating types
    type_table: Option<Rc<RefCell<TypeTable>>>,

    // --- Current expansion context ---
    /// Position where the macro was invoked
    pub call_position: SourceLocation,
    /// Expression calls can collect diagnostics before their live typer exists.
    pub(crate) is_expression_macro: bool,

    /// Class being built (for @:build macros)
    pub build_class: Option<BuildClassContext>,

    /// Current module path (e.g., "com.example.MyModule")
    pub current_module: Option<String>,

    /// Current method name (if macro is called from within a method)
    pub current_method: Option<String>,

    /// Current class name (if macro is called from within a class)
    pub current_class: Option<String>,

    pub(crate) local_type: Option<TypeId>,
    pub(crate) call_arguments: Option<Vec<parser::Expr>>,

    // --- Conditional compilation ---
    /// Conditional compilation defines (-D flags)
    pub defines: BTreeMap<String, String>,

    /// Resource lookup order, shared with the compilation's module resolver.
    pub class_paths: Vec<std::path::PathBuf>,
    pub dependencies: super::dependencies::Dependencies,
    pub(crate) resources: super::assets::Resources,

    // --- Output collectors ---
    /// Diagnostics emitted by the macro
    pub diagnostics: Vec<MacroDiagnostic>,

    /// Types defined by the macro via defineType()
    pub defined_types: Vec<DefinedType>,
    /// `onAfterTyping`/`onGenerate` callbacks registered by this context's
    /// macros, as (hook, callback).
    pub(crate) hooks: Vec<(String, MacroValue)>,

    /// Fields modified/added by @:build macros
    pub build_fields: Option<Vec<BuildField>>,
}

/// Reference to the symbol table (allows read-only access)
pub struct SymbolTableRef {
    ptr: *const SymbolTable,
}

impl SymbolTableRef {
    /// Create a new reference to a symbol table
    ///
    /// # Safety
    /// The caller must ensure the SymbolTable outlives this reference.
    pub unsafe fn new(table: &SymbolTable) -> Self {
        Self {
            ptr: table as *const SymbolTable,
        }
    }

    fn get(&self) -> &SymbolTable {
        unsafe { &*self.ptr }
    }
}

/// Context for @:build macro expansion on a class
#[derive(Debug, Clone)]
pub struct BuildClassContext {
    /// The class name
    pub class_name: String,
    /// Fully qualified name
    pub qualified_name: String,
    /// Symbol ID of the class (if resolved)
    pub symbol_id: Option<SymbolId>,
    /// Fields of the class before macro modification
    pub fields: Vec<BuildField>,
    /// The class's path as haxe names it: its package, plus `_Module` for a
    /// private type.
    pub pack: Vec<String>,
    /// The file the class is declared in, which its fields' positions name.
    pub source_file: Option<String>,
}

/// A field representation for build macros
///
/// Corresponds to `haxe.macro.Expr.Field` from the stdlib.
#[derive(Debug, Clone)]
pub struct BuildField {
    /// Field name
    pub name: String,
    /// Field kind
    pub kind: BuildFieldKind,
    /// Access modifiers
    pub access: Vec<FieldAccess>,
    /// Position/location
    pub pos: SourceLocation,
    /// Documentation string
    pub doc: Option<String>,
    /// Metadata annotations
    pub meta: Vec<FieldMeta>,
}

/// Kind of a build field
#[derive(Debug, Clone)]
pub enum BuildFieldKind {
    /// Variable field: `var x:Type = value;`
    Var {
        type_hint: Option<parser::Type>,
        expr: Option<Box<parser::Expr>>,
    },
    /// Function field: `function foo() {}`
    Function {
        params: Vec<parser::FunctionParam>,
        return_type: Option<parser::Type>,
        body: Option<Box<parser::Expr>>,
    },
    /// Property field: `var x(get, set):Type;`
    Property {
        get: String,
        set: String,
        type_hint: Option<parser::Type>,
        expr: Option<Box<parser::Expr>>,
    },
}

/// Access modifiers for build fields
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldAccess {
    Public,
    Private,
    Static,
    Override,
    Inline,
    Dynamic,
    Final,
    Extern,
    Abstract,
    Overload,
}

/// Metadata on a build field
#[derive(Debug, Clone)]
pub struct FieldMeta {
    /// Metadata name (e.g., "deprecated", "noCompletion")
    pub name: String,
    /// Optional arguments
    pub params: Vec<MacroValue>,
    /// Position
    pub pos: SourceLocation,
}

/// A type defined at compile time via Context.defineType()
#[derive(Debug, Clone)]
pub struct DefinedType {
    /// Package path (e.g., vec!["com", "example"])
    pub pack: Vec<String>,
    /// Type name
    pub name: String,
    /// Kind of type (class, interface, enum, typedef)
    pub kind: DefinedTypeKind,
    /// Fields for class/interface types
    pub fields: Vec<BuildField>,
    /// The fields as the macro built them, for lowering the type into the
    /// module.
    pub field_values: Vec<MacroValue>,
    pub type_params: Vec<parser::TypeParam>,
    /// The class a `TDClass` extends.
    pub superclass: Option<parser::Type>,
    /// The interfaces a `TDClass` implements.
    pub interfaces: Vec<parser::Type>,
    /// Position where defineType was called
    pub pos: SourceLocation,
}

impl DefinedType {
    pub(crate) fn qualified_name(&self) -> String {
        self.pack
            .iter()
            .chain(std::iter::once(&self.name))
            .cloned()
            .collect::<Vec<_>>()
            .join(".")
    }
}

/// Kind of a compile-time defined type
#[derive(Debug, Clone)]
pub enum DefinedTypeKind {
    Class,
    Interface,
    Enum,
    TypeAlias { target: String },
}

// === MacroContext Implementation ===

impl MacroContext {
    /// Create a new empty context (no compiler state attached)
    pub fn new() -> Self {
        Self {
            symbol_table: None,
            type_table: None,
            call_position: SourceLocation::unknown(),
            is_expression_macro: false,
            build_class: None,
            current_module: None,
            current_method: None,
            current_class: None,
            local_type: None,
            call_arguments: None,
            defines: BTreeMap::new(),
            class_paths: Vec::new(),
            dependencies: Default::default(),
            resources: Default::default(),
            typer: None,
            monomorphs: std::collections::BTreeSet::new(),
            mono_bindings: BTreeMap::new(),
            anon_extends: BTreeMap::new(),
            diagnostics: Vec::new(),
            defined_types: Vec::new(),
            hooks: Vec::new(),
            build_fields: None,
        }
    }

    /// Create a context with compiler state attached
    ///
    /// # Safety
    /// The caller must ensure the SymbolTable outlives this context.
    pub unsafe fn with_compiler_state(
        symbol_table: &SymbolTable,
        type_table: Rc<RefCell<TypeTable>>,
    ) -> Self {
        unsafe {
            Self {
                symbol_table: Some(SymbolTableRef::new(symbol_table)),
                type_table: Some(type_table),
                call_position: SourceLocation::unknown(),
                is_expression_macro: false,
                build_class: None,
                current_module: None,
                current_method: None,
                current_class: None,
                local_type: None,
                call_arguments: None,
                defines: BTreeMap::new(),
                class_paths: Vec::new(),
                dependencies: Default::default(),
                resources: Default::default(),
                typer: None,
                monomorphs: std::collections::BTreeSet::new(),
                mono_bindings: BTreeMap::new(),
                anon_extends: BTreeMap::new(),
                diagnostics: Vec::new(),
                defined_types: Vec::new(),
                hooks: Vec::new(),
                build_fields: None,
            }
        }
    }

    /// Set the macro call position
    pub fn set_call_position(&mut self, pos: SourceLocation) {
        self.call_position = pos;
    }

    pub fn resource(&self, name: &str) -> Option<Vec<u8>> {
        self.resources.lock().unwrap().get(name).cloned()
    }

    /// Install the live typer for the span of one deferred re-expansion.
    ///
    /// # Safety
    /// The typer must outlive every dispatch until `clear_typer` runs. The
    /// caller pairs the two around a single `expand_macro_call`.
    pub unsafe fn set_typer(&mut self, typer: &mut dyn MacroTyper) {
        unsafe {
            self.typer = Some(TyperRef::new(typer));
        }
    }

    /// Remove the installed typer and the call-scoped monomorph state.
    /// Idempotent.
    pub fn clear_typer(&mut self) {
        self.typer = None;
        self.monomorphs.clear();
        self.mono_bindings.clear();
        self.anon_extends.clear();
    }

    /// The ADT constructor view of a Type value, for pattern matching.
    pub fn project_type(&mut self, id: TypeId) -> Option<(String, Vec<MacroValue>)> {
        let t = self.typer.as_mut()?;
        t.get().type_adt_view(id)
    }

    pub fn type_ref_view(&mut self, id: TypeId) -> Option<MacroValue> {
        if let Some(&bound) = self.mono_bindings.get(&id) {
            return Some(MacroValue::Type(bound));
        }
        // A copy: the typer's view of the type is left as it is.
        let mut view = match self.typer.as_mut()?.get().type_ref_view(id)? {
            MacroValue::Object(fields) => MacroValue::Object(fields.copy()),
            view => view,
        };
        if let (Some(extends), MacroValue::Object(fields)) = (self.anon_extends.get(&id), &mut view)
        {
            let types = extends.iter().map(|&t| MacroValue::Type(t)).collect();
            let reference = ObjectFields::from([("__ref__".to_string(), MacroValue::array(types))]);
            fields.write(|fields| {
                fields.insert(
                    "status".to_string(),
                    MacroValue::Enum(
                        Arc::from("AnonStatus"),
                        Arc::from("AExtend"),
                        Arc::new(vec![MacroValue::object(reference)]),
                    ),
                )
            });
        }
        if self.local_type == Some(id)
            && let Some(class) = &self.build_class
            && let MacroValue::Object(fields) = &view
        {
            let module = self
                .current_module
                .as_deref()
                .map(|m| MacroValue::String(Arc::from(m)))
                .unwrap_or(MacroValue::Null);
            let position = MacroValue::Position(self.call_position);
            fields.write(|fields| {
                fields.insert(
                    "pack".to_string(),
                    MacroValue::array(
                        class
                            .pack
                            .iter()
                            .map(|p| MacroValue::String(Arc::from(p.as_str())))
                            .collect(),
                    ),
                );
                fields.insert("module".to_string(), module);
                fields.insert("pos".to_string(), position);
            });
        }
        Some(view)
    }

    pub fn type_children(&mut self, id: TypeId) -> Option<Vec<TypeId>> {
        Some(self.typer.as_mut()?.get().type_children(id))
    }

    pub fn rebuild_type(&mut self, id: TypeId, children: &[TypeId]) -> Option<TypeId> {
        Some(self.typer.as_mut()?.get().rebuild_type(id, children))
    }

    /// A `haxe.macro.Type` value in whatever shape a macro produced it,
    /// resolved back to a TypeId: an opaque handle as-is, a constructed
    /// `TType(def, [args])` re-instantiated, any other constructor by its
    /// def-handle payload slot.
    pub fn coerce_type_value(&mut self, value: &MacroValue) -> Option<TypeId> {
        match value {
            MacroValue::Type(id) => Some(*id),
            MacroValue::Enum(_, variant, payload) => {
                if &**variant == "TFun" {
                    let Some(MacroValue::Array(parameters)) = payload.first() else {
                        return None;
                    };
                    let arguments = parameters
                        .read()
                        .iter()
                        .map(|parameter| match parameter {
                            MacroValue::Object(fields) => Some((
                                fields
                                    .read()
                                    .get("name")
                                    .map(MacroValue::to_display_string)
                                    .unwrap_or_default(),
                                matches!(fields.read().get("opt"), Some(MacroValue::Bool(true))),
                                self.coerce_type_value(fields.read().get("t")?)?,
                            )),
                            value => Some((String::new(), false, self.coerce_type_value(value)?)),
                        })
                        .collect::<Option<Vec<_>>>()?;
                    let return_type = self.coerce_type_value(payload.get(1)?)?;
                    return self
                        .typer
                        .as_mut()?
                        .get()
                        .function_type(arguments, return_type);
                }
                let def = match payload.first() {
                    Some(MacroValue::Type(id)) => *id,
                    _ => return None,
                };
                if matches!(&**variant, "TType" | "TInst" | "TEnum" | "TAbstract") {
                    if let Some(MacroValue::Array(items)) = payload.get(1) {
                        let args: Option<Vec<TypeId>> = items
                            .read()
                            .iter()
                            .map(|v| match v {
                                MacroValue::Type(id) => Some(*id),
                                _ => None,
                            })
                            .collect();
                        // A class, enum or abstract handle without arguments is the type
                        // itself, instantiated or not; a typedef is rebuilt as given.
                        if let Some(args) =
                            args.filter(|args| &**variant == "TType" || !args.is_empty())
                        {
                            let t = self.typer.as_mut()?;
                            // A handle that is no declaration (`Array`, `Null`, a
                            // basic type) stands for the type itself.
                            return t.get().instantiate_alias(def, args).or(Some(def));
                        }
                    }
                }
                Some(def)
            }
            _ => None,
        }
    }

    /// Copy another context's installed typer into this one. The interpreter
    /// builds its own context per expansion; this is how the typer installed
    /// on the expander's context reaches it. Sound for the same reason and
    /// span as `set_typer`: both copies die before `clear_typer` runs.
    pub fn adopt_typer_from(&mut self, other: &MacroContext) {
        self.typer = other.typer;
    }

    /// Whether a live typer is installed (deferred re-expansion in progress).
    pub fn has_typer(&self) -> bool {
        self.typer.is_some()
    }

    /// Scope `Context.withImports` imports on the live typer, if installed.
    pub fn enter_imports(&mut self, imports: &[String], usings: &[String]) -> Option<[usize; 2]> {
        Some(self.typer.as_mut()?.get().enter_imports(imports, usings))
    }

    pub fn exit_imports(&mut self, token: [usize; 2]) {
        if let Some(typer) = self.typer.as_mut() {
            typer.get().exit_imports(token);
        }
    }

    /// `TypeTools.toString` / `Std.string` rendering for a `Type` value, when
    /// the live typer is installed.
    pub fn format_type(&mut self, id: TypeId, constructor_form: bool) -> Option<String> {
        // A bound monomorph prints as what it was bound to.
        let mut id = id;
        let mut hops = 0;
        while let Some(&bound) = self.mono_bindings.get(&id) {
            id = bound;
            hops += 1;
            if hops > 32 {
                break;
            }
        }
        let t = self.typer.as_mut()?;
        Some(if constructor_form {
            t.get().type_std_string(id)
        } else {
            t.get().type_display(id)
        })
    }

    /// Set the build class context (for @:build macros)
    pub fn set_build_class(&mut self, ctx: BuildClassContext) {
        // Initialize build_fields from the class fields
        self.build_fields = Some(ctx.fields.clone());
        self.build_class = Some(ctx);
    }

    // ==========================================================
    // Context API methods (matching haxe.macro.Context)
    // ==========================================================

    /// `Context.error(msg, pos)` — Emit a compilation error
    ///
    /// Adds an error diagnostic and returns a MacroError to abort the macro.
    pub fn error(&mut self, msg: &str, pos: SourceLocation) -> MacroError {
        self.diagnostics.push(MacroDiagnostic::error(msg, pos));
        MacroError::ContextError {
            method: "error".to_string(),
            message: msg.to_string(),
            location: pos,
        }
    }

    /// `Context.fatalError(msg, pos)` — Emit a fatal compilation error
    pub fn fatal_error(&mut self, msg: &str, pos: SourceLocation) -> MacroError {
        self.diagnostics
            .push(MacroDiagnostic::error(format!("[fatal] {}", msg), pos));
        MacroError::ContextError {
            method: "fatalError".to_string(),
            message: msg.to_string(),
            location: pos,
        }
    }

    /// `Context.reportError(msg, pos)` — Emit error without aborting
    pub fn report_error(&mut self, msg: &str, pos: SourceLocation) {
        self.diagnostics.push(MacroDiagnostic::error(msg, pos));
    }

    /// `Context.warning(msg, pos)` — Emit a compilation warning
    pub fn warning(&mut self, msg: &str, pos: SourceLocation) {
        self.diagnostics.push(MacroDiagnostic::warning(msg, pos));
    }

    /// `Context.info(msg, pos)` — Emit a compilation info message
    pub fn info(&mut self, msg: &str, pos: SourceLocation) {
        self.diagnostics.push(MacroDiagnostic::info(msg, pos));
    }

    /// `Context.currentPos()` — Get the position where the macro was called
    pub fn current_pos(&self) -> MacroValue {
        MacroValue::Position(self.call_position)
    }

    /// `Context.getLocalClass()` — Get a `Ref<ClassType>`-like value for
    /// the current class. In Haxe's macro API the result is a `Null<Ref<T>>`
    /// that you call `.get()` on to dereference. We model that with an
    /// Object that carries the class info directly; `.get()` on objects is
    /// a passthrough (see `method_call` / `field_access`) so both
    /// `cls.get().name` and `cls.name` resolve to the class name.
    pub fn get_local_class(&self) -> MacroValue {
        match &self.current_class {
            Some(name) => {
                let mut obj = ObjectFields::new();
                obj.insert(
                    "name".to_string(),
                    MacroValue::String(Arc::from(name.as_str())),
                );
                // Mirror tink-style class metadata where reasonable.
                if let Some(build) = &self.build_class {
                    obj.insert(
                        "pack".to_string(),
                        MacroValue::array(
                            build
                                .pack
                                .iter()
                                .map(|p| MacroValue::String(Arc::from(p.as_str())))
                                .collect(),
                        ),
                    );
                    obj.insert(
                        "module".to_string(),
                        MacroValue::String(Arc::from(build.qualified_name.as_str())),
                    );
                }
                MacroValue::object(obj)
            }
            None => MacroValue::Null,
        }
    }

    /// `Context.getLocalModule()` — Get the current module path
    pub fn get_local_module(&self) -> MacroValue {
        match &self.current_module {
            Some(path) => MacroValue::String(Arc::from(path.as_str())),
            None => MacroValue::Null,
        }
    }

    /// `Context.getLocalMethod()` — Get the current method name (or Null)
    pub fn get_local_method(&self) -> MacroValue {
        match &self.current_method {
            Some(name) => MacroValue::String(Arc::from(name.as_str())),
            None => MacroValue::Null,
        }
    }

    /// `Context.defined(flag)` — Check if a conditional compilation flag is set
    pub fn defined(&self, flag: &str) -> MacroValue {
        MacroValue::Bool(self.defines.contains_key(flag))
    }

    /// `Context.definedValue(key)` — Get value of a conditional compilation flag
    pub fn defined_value(&self, key: &str) -> MacroValue {
        match self.defines.get(key) {
            Some(val) => MacroValue::String(Arc::from(val.as_str())),
            None => MacroValue::Null,
        }
    }

    /// `Context.getDefines()` — Get all conditional compilation defines
    pub fn get_defines(&self) -> MacroValue {
        let mut obj = ObjectFields::new();
        for (k, v) in &self.defines {
            obj.insert(k.clone(), MacroValue::String(Arc::from(v.as_str())));
        }
        MacroValue::object(obj)
    }

    /// `Context.getType(name)` — Resolve a type by its qualified name
    ///
    /// Returns a MacroValue::Type(TypeId) or an error if not found.
    pub fn get_type(
        &mut self,
        name: &str,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let Some(typer) = self.typer.as_mut() else {
            return Err(MacroError::NeedsTyper { location });
        };
        match typer.get().resolve_type_by_name(name) {
            Ok(id) => Ok(MacroValue::Type(id)),
            Err(message) => match typer.get().module_for_unresolved_type(name) {
                Some(name) => Err(MacroError::NeedsModule { name, location }),
                None => Err(MacroError::ContextError {
                    method: "getType".to_string(),
                    message,
                    location,
                }),
            },
        }
    }

    pub(crate) fn get_defined_type(
        &mut self,
        definition: &DefinedType,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let Some(typer) = self.typer.as_mut() else {
            return Err(MacroError::NeedsTyper { location });
        };
        typer
            .get()
            .resolve_defined_type(definition)
            .map(MacroValue::Type)
            .map_err(|message| MacroError::ContextError {
                method: "getType".into(),
                message,
                location,
            })
    }

    /// `Context.typeof(expr)` — Get the type of an expression.
    ///
    /// Answerable only while the live typer is installed (deferred
    /// re-expansion during lowering). Before that, the error below is the
    /// signal the expander reads to defer the whole macro call.
    pub fn typeof_expr(
        &mut self,
        expr: &parser::Expr,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let Some(typer) = self.typer.as_mut() else {
            return Err(MacroError::NeedsTyper { location });
        };
        match typer.get().type_expr_in_scope(expr) {
            Ok(id) => Ok(MacroValue::Type(id)),
            Err(message) => Err(MacroError::ContextError {
                method: "typeof".to_string(),
                message,
                location,
            }),
        }
    }

    /// `Context.typeExpr(expr)` — type an expression, returning a TypedExpr
    /// view with source retained for `Context.storeTypedExpr`.
    pub fn type_expr(
        &mut self,
        expr: &parser::Expr,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let typed = self.typeof_expr(expr, location).map_err(|e| match e {
            MacroError::ContextError {
                message, location, ..
            } => MacroError::ContextError {
                method: "typeExpr".to_string(),
                message,
                location,
            },
            other => other,
        })?;
        let mut obj = ObjectFields::new();
        obj.insert("t".to_string(), typed);
        obj.insert("pos".to_string(), MacroValue::Position(location));
        // The expression itself, so `Context.storeTypedExpr` can give back what
        // was typed. A real typed AST is not kept, and this round trip is what
        // the `storeTypedExpr(typeExpr(e))` idiom actually needs.
        let source = MacroValue::Expr(Arc::new(expr.clone()));
        obj.insert("__source__".to_string(), source.clone());
        let typed_def = match self
            .typed_literal(expr, location)
            .or_else(|| self.typed_field_access(expr))
        {
            Some(def) => def,
            None => self.typed_binop(expr, location).unwrap_or(source),
        };
        obj.insert("expr".to_string(), typed_def);
        Ok(MacroValue::object(obj))
    }

    fn typed_literal(
        &mut self,
        expr: &parser::Expr,
        location: SourceLocation,
    ) -> Option<MacroValue> {
        use super::value::MacroValue as V;
        use parser::ExprKind;
        let enumeration = |owner: &str, name: &str, args: Vec<V>| {
            V::Enum(Arc::from(owner), Arc::from(name), Arc::new(args))
        };
        let (name, args) = match &expr.kind {
            ExprKind::Int(value) => ("TInt", vec![V::Int(*value)]),
            ExprKind::Float(value) => ("TFloat", vec![V::from_str(&value.to_string())]),
            ExprKind::String(value) => ("TString", vec![V::from_str(value)]),
            ExprKind::Bool(value) => ("TBool", vec![V::Bool(*value)]),
            ExprKind::Null => ("TNull", Vec::new()),
            ExprKind::This => ("TThis", Vec::new()),
            ExprKind::Super => ("TSuper", Vec::new()),
            ExprKind::Paren(inner) => {
                return Some(enumeration(
                    "TypedExprDef",
                    "TParenthesis",
                    vec![self.type_expr(inner, location).ok()?],
                ));
            }
            ExprKind::Cast { expr: inner, .. } => {
                return Some(enumeration(
                    "TypedExprDef",
                    "TCast",
                    vec![self.type_expr(inner, location).ok()?, V::Null],
                ));
            }
            _ => return None,
        };
        Some(enumeration(
            "TypedExprDef",
            "TConst",
            vec![enumeration("TConstant", name, args)],
        ))
    }

    /// `TBinop(op, e1, e2)` for a binary operation, each operand typed in turn.
    fn typed_binop(&mut self, expr: &parser::Expr, location: SourceLocation) -> Option<MacroValue> {
        let parser::ExprKind::Binary { left, op, right } = &expr.kind else {
            return None;
        };
        // `is` reifies as EIs, not EBinop.
        if matches!(op, parser::BinaryOp::Is) {
            return None;
        }
        let MacroValue::Enum(_, _, payload) = super::expr_adt::def_of(&expr.kind, expr.span)?
        else {
            return None;
        };
        let op = payload.first()?.clone();
        let left = self.type_expr(left, location).ok()?;
        let right = self.type_expr(right, location).ok()?;
        Some(MacroValue::Enum(
            Arc::from("TypedExprDef"),
            Arc::from("TBinop"),
            Arc::new(vec![op, left, right]),
        ))
    }

    /// `TField(e, access)` for a field read, the typed shape macros inspect:
    /// FInstance / FClosure on a class, FAnon / FClosure(null) on a structure.
    fn typed_field_access(&mut self, expr: &parser::Expr) -> Option<MacroValue> {
        if let Some((enum_type, field)) = self.typer.as_mut()?.get().enum_constructor_access(expr) {
            let value = |name: &str, args| {
                MacroValue::Enum(Arc::from("FieldAccess"), Arc::from(name), Arc::new(args))
            };
            let reference = MacroValue::Type(enum_type);
            let module = MacroValue::Enum(
                Arc::from("ModuleType"),
                Arc::from("TEnumDecl"),
                Arc::new(vec![reference.clone()]),
            );
            let receiver = MacroValue::object(ObjectFields::from([
                ("t".to_string(), reference.clone()),
                (
                    "expr".to_string(),
                    MacroValue::Enum(
                        Arc::from("TypedExprDef"),
                        Arc::from("TTypeExpr"),
                        Arc::new(vec![module]),
                    ),
                ),
            ]));
            return Some(MacroValue::Enum(
                Arc::from("TypedExprDef"),
                Arc::from("TField"),
                Arc::new(vec![receiver, value("FEnum", vec![reference, field])]),
            ));
        }
        let parser::ExprKind::Field {
            expr: receiver,
            field,
            ..
        } = &expr.kind
        else {
            return None;
        };
        let typer = self.typer.as_mut()?;
        let receiver_ty = typer.get().type_expr_in_scope(receiver).ok()?;
        let receiver_ty = typer
            .get()
            .forwarded_receiver(receiver_ty, field)
            .unwrap_or(receiver_ty);
        let (on_class, is_method) = typer.get().field_access_kind(receiver_ty, field)?;
        let enum_value = |e: &str, v: &str, args: Vec<MacroValue>| {
            MacroValue::Enum(Arc::from(e), Arc::from(v), Arc::new(args))
        };
        let mut field_info = ObjectFields::new();
        field_info.insert(
            "name".to_string(),
            MacroValue::String(Arc::from(field.as_str())),
        );
        let cf = MacroValue::object(field_info);
        let class_ref = MacroValue::Type(receiver_ty);
        let no_params = MacroValue::array(Vec::new());
        let access = match (on_class, is_method) {
            (true, false) => enum_value("FieldAccess", "FInstance", vec![class_ref, no_params, cf]),
            (true, true) => {
                let mut co = ObjectFields::new();
                co.insert("c".to_string(), class_ref);
                co.insert("params".to_string(), no_params);
                enum_value("FieldAccess", "FClosure", vec![MacroValue::object(co), cf])
            }
            (false, true) => enum_value("FieldAccess", "FClosure", vec![MacroValue::Null, cf]),
            (false, false) => enum_value("FieldAccess", "FAnon", vec![cf]),
        };
        let mut typed_receiver = ObjectFields::new();
        typed_receiver.insert("t".to_string(), MacroValue::Type(receiver_ty));
        typed_receiver.insert(
            "__source__".to_string(),
            MacroValue::Expr(Arc::new((**receiver).clone())),
        );
        Some(enum_value(
            "TypedExprDef",
            "TField",
            vec![MacroValue::object(typed_receiver), access],
        ))
    }

    /// `Context.parse(expr, pos)` — Parse a string as Haxe code
    ///
    /// Returns the parsed expression as a MacroValue::Expr.
    pub fn parse(&self, code: &str, location: SourceLocation) -> Result<MacroValue, MacroError> {
        // Wrap in a class/function context so the parser can handle it
        let wrapper = format!("{PARSE_PREFIX}{code}; }} }}");

        // Haxe reports a syntax error here; the legacy parser's partial
        // result would hide it.
        let file = parser::parse_haxe_file_strict("__macro_parse__", &wrapper).map_err(|e| {
            MacroError::ContextError {
                method: "parse".to_string(),
                message: format!("parse error: {:?}", e),
                location,
            }
        })?;

        // Extract the expression from the parsed wrapper
        if let Some(expr) = extract_body_expr(&file) {
            Ok(MacroValue::Expr(Arc::new(expr)))
        } else {
            Err(MacroError::ContextError {
                method: "parse".to_string(),
                message: "failed to extract expression from parsed code".to_string(),
                location,
            })
        }
    }

    /// `Context.makeExpr(value, pos)` — Build an AST expression from a value
    pub fn make_expr(
        &self,
        value: &MacroValue,
        _location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let expr = super::ast_bridge::value_to_expr(value);
        Ok(MacroValue::Expr(Arc::new(expr)))
    }

    /// `Context.getBuildFields()` — Get fields of the class being built
    ///
    /// Only available in @:build macro context.
    pub fn get_build_fields(&self, location: SourceLocation) -> Result<MacroValue, MacroError> {
        let fields = self
            .build_fields
            .as_ref()
            .ok_or_else(|| MacroError::ContextError {
                method: "getBuildFields".to_string(),
                message: "getBuildFields() is only available in @:build macro context".to_string(),
                location,
            })?;

        // Convert build fields to an array of objects
        // A display request positions the fields in their file, so a macro
        // can place the cursor; other compiles keep the spans editors index.
        let source = self
            .build_class
            .as_ref()
            .and_then(|build| build.source_file.clone())
            .filter(|_| super::display::cursor().is_some())
            .or_else(|| named_file(self.call_position.file_id).map(|(file, _)| file));
        let field_values: Vec<MacroValue> = fields
            .iter()
            .map(build_field_to_value)
            .map(|value| {
                source.as_deref().map_or_else(
                    || value.clone(),
                    |file| super::ast_bridge::with_source_positions(&value, file),
                )
            })
            .collect();

        Ok(MacroValue::array(field_values))
    }

    /// `Context.defineType(typeDefinition)` — Define a new type at compile time
    pub fn define_type(
        &mut self,
        type_def: DefinedType,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // Validate the type definition
        if type_def.name.is_empty() {
            return Err(MacroError::ContextError {
                method: "defineType".to_string(),
                message: "type name cannot be empty".to_string(),
                location,
            });
        }

        // Check for duplicate definitions
        if self
            .defined_types
            .iter()
            .any(|t| t.name == type_def.name && t.pack == type_def.pack)
        {
            return Err(MacroError::ContextError {
                method: "defineType".to_string(),
                message: format!(
                    "type '{}.{}' already defined",
                    type_def.pack.join("."),
                    type_def.name
                ),
                location,
            });
        }

        self.defined_types.push(type_def);
        Ok(MacroValue::Null)
    }

    /// `Context.getPosInfos(pos)` — Get position information
    pub fn get_pos_infos(&self, pos: &SourceLocation) -> MacroValue {
        let mut obj = ObjectFields::new();
        let (file, min, max) = match named_file(pos.file_id) {
            Some((name, _)) => {
                let text = named_file_source(pos.file_id);
                let offset = |byte| {
                    text.as_deref()
                        .map_or(byte, |text| character_offset(text, byte))
                };
                (
                    MacroValue::from_str(&name),
                    offset(pos.byte_offset),
                    offset(pos.column),
                )
            }
            None => (
                MacroValue::Int(pos.file_id as i64),
                pos.byte_offset,
                pos.byte_offset,
            ),
        };
        obj.insert("file".to_string(), file);
        obj.insert("min".to_string(), MacroValue::Int(min as i64));
        obj.insert("max".to_string(), MacroValue::Int(max as i64));
        MacroValue::object(obj)
    }

    /// `Context.makePosition(inf)` — Build a position from info object
    pub fn make_position(&self, info: &MacroValue) -> Result<MacroValue, MacroError> {
        if let MacroValue::Object(obj) = info {
            let min = obj.read().get("min").and_then(|v| v.as_int()).unwrap_or(0) as u32;
            let max = obj.read().get("max").and_then(|v| v.as_int()).unwrap_or(0) as u32;
            let file = obj
                .read()
                .get("file")
                .map(super::ast_bridge::unwrap_expr_value);
            if let Some(MacroValue::String(name)) = file {
                let id = named_file_id(&name);
                let text = named_file_source(id);
                let offset = |character| {
                    text.as_deref()
                        .map_or(character, |text| byte_offset(text, character))
                };
                return Ok(MacroValue::Position(SourceLocation::new(
                    id,
                    0,
                    offset(max),
                    offset(min),
                )));
            }
            let file_id = obj.read().get("file").and_then(|v| v.as_int()).unwrap_or(0) as u32;

            Ok(MacroValue::Position(SourceLocation::new(
                file_id, 0, 0, min,
            )))
        } else {
            Err(MacroError::TypeError {
                message: "makePosition expects an object with {file, min, max}".to_string(),
                location: SourceLocation::unknown(),
            })
        }
    }

    // ==========================================================
    // Method dispatch — called from the interpreter
    // ==========================================================

    /// Dispatch a Context method call from the interpreter.
    ///
    /// Maps `Context.methodName(args)` calls to the appropriate method.
    pub fn dispatch(
        &mut self,
        method: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        match method {
            "addResource" => {
                let name = args
                    .first()
                    .and_then(MacroValue::as_string)
                    .ok_or_else(|| MacroError::TypeError {
                        message: "Context.addResource expects a name string".into(),
                        location,
                    })?;
                let bytes = args
                    .get(1)
                    .and_then(super::assets::bytes_data)
                    .ok_or_else(|| MacroError::TypeError {
                        message: "Context.addResource expects Bytes".into(),
                        location,
                    })?;
                self.resources
                    .lock()
                    .unwrap()
                    .insert(name.to_owned(), bytes);
                Ok(MacroValue::Null)
            }
            "getResources" => Ok(MacroValue::map(
                self.resources
                    .lock()
                    .unwrap()
                    .entries()
                    .map(|(name, bytes)| {
                        (
                            MacroValue::from_str(name),
                            super::assets::bytes_value(bytes.clone()),
                        )
                    })
                    .collect::<Vec<_>>(),
            )),
            "error" => {
                let msg = arg_as_string(args, 0, "error", location)?;
                let pos = arg_as_position(args, 1).unwrap_or(location);
                Err(self.error(&msg, pos))
            }
            "fatalError" => {
                let msg = arg_as_string(args, 0, "fatalError", location)?;
                let pos = arg_as_position(args, 1).unwrap_or(location);
                Err(self.fatal_error(&msg, pos))
            }
            "reportError" => {
                let msg = arg_as_string(args, 0, "reportError", location)?;
                let pos = arg_as_position(args, 1).unwrap_or(location);
                self.report_error(&msg, pos);
                Ok(MacroValue::Null)
            }
            "warning" => {
                let msg = arg_as_string(args, 0, "warning", location)?;
                let pos = arg_as_position(args, 1).unwrap_or(location);
                self.warning(&msg, pos);
                Ok(MacroValue::Null)
            }
            "info" => {
                let msg = arg_as_string(args, 0, "info", location)?;
                let pos = arg_as_position(args, 1).unwrap_or(location);
                self.info(&msg, pos);
                Ok(MacroValue::Null)
            }
            "currentPos" => Ok(self.current_pos()),
            "containsDisplayPosition" => Ok(MacroValue::Bool(
                args.first().is_some_and(contains_display_position),
            )),
            "getDisplayMode" => Ok(MacroValue::Enum(
                Arc::from("DisplayMode"),
                Arc::from(if super::display::cursor().is_some() {
                    "Default"
                } else {
                    "None"
                }),
                Arc::new(Vec::new()),
            )),
            "getLocalClass" => Ok(self.get_local_class()),
            "getLocalType" => Ok(self
                .local_type
                .map(MacroValue::Type)
                .unwrap_or(MacroValue::Null)),
            "getCallArguments" => Ok(self
                .call_arguments
                .as_ref()
                .map(|args| {
                    MacroValue::array(
                        args.iter()
                            .cloned()
                            .map(|e| MacroValue::Expr(Arc::new(e)))
                            .collect(),
                    )
                })
                .unwrap_or(MacroValue::Null)),
            "getLocalModule" => Ok(self.get_local_module()),
            "getLocalMethod" => Ok(self.get_local_method()),
            "defined" => {
                let flag = arg_as_string(args, 0, "defined", location)?;
                Ok(self.defined(&flag))
            }
            "definedValue" => {
                let key = arg_as_string(args, 0, "definedValue", location)?;
                Ok(self.defined_value(&key))
            }
            "getDefines" => Ok(self.get_defines()),
            "getClassPath" => Ok(MacroValue::array(
                self.class_paths
                    .iter()
                    .map(|path| {
                        let mut path = path.to_string_lossy().into_owned();
                        if !path.is_empty() && !path.ends_with(std::path::MAIN_SEPARATOR) {
                            path.push(std::path::MAIN_SEPARATOR);
                        }
                        MacroValue::String(Arc::from(path))
                    })
                    .collect(),
            )),
            "registerModuleDependency" => {
                let module = arg_as_string(args, 0, method, location)?;
                let file = arg_as_string(args, 1, method, location)?;
                self.dependencies.register(module, file.into());
                Ok(MacroValue::Null)
            }
            "resolvePath" => {
                let name = arg_as_string(args, 0, "resolvePath", location)?;
                let requested = std::path::Path::new(&name);
                let found = if requested.is_absolute() {
                    self.dependencies.register_read(requested);
                    requested.exists().then(|| requested.to_path_buf())
                } else {
                    self.class_paths
                        .iter()
                        .map(|root| root.join(requested))
                        .find(|path| {
                            self.dependencies.register_read(path);
                            path.exists()
                        })
                };
                found
                    .map(|path| MacroValue::String(Arc::from(path.to_string_lossy().as_ref())))
                    .ok_or_else(|| MacroError::ContextError {
                        method: "resolvePath".into(),
                        message: format!("File not found '{name}'"),
                        location,
                    })
            }
            // `Context.getExpectedType()` — answered by the live typer at a
            // deferred call site; null outside one (a build macro has no
            // call position to expect anything).
            "getExpectedType" => Ok(self
                .typer
                .as_mut()
                .and_then(|typer| typer.get().expected_type())
                .map(MacroValue::Type)
                .unwrap_or(MacroValue::Null)),
            "follow" | "followWithAbstracts" => {
                let id = args
                    .first()
                    .and_then(|v| self.coerce_type_value(v))
                    .ok_or_else(|| MacroError::ContextError {
                        method: method.to_string(),
                        message: "follow expects a Type argument".to_string(),
                        location,
                    })?;
                let mut id = id;
                let mut seen = std::collections::BTreeSet::new();
                while seen.insert(id) {
                    let Some(&bound) = self.mono_bindings.get(&id) else {
                        break;
                    };
                    id = bound;
                }
                let Some(typer) = self.typer.as_mut() else {
                    return Err(MacroError::NeedsTyper { location });
                };
                let once = matches!(args.get(1), Some(MacroValue::Bool(true)));
                let extends = typer.get().extension_types(id);
                let followed = typer
                    .get()
                    .follow_type(id, once, method == "followWithAbstracts");
                if let Some(extends) = extends {
                    self.anon_extends.insert(followed, extends);
                }
                Ok(MacroValue::Type(followed))
            }
            "applyTypeParameters" => {
                let Some(value) = args.first() else {
                    return Err(MacroError::ContextError {
                        method: method.to_string(),
                        message: "applyTypeParameters expects a Type and two arrays".to_string(),
                        location,
                    });
                };
                let Some(id) = self.coerce_type_value(value) else {
                    return Err(MacroError::ContextError {
                        method: method.to_string(),
                        message: "applyTypeParameters expects a Type".to_string(),
                        location,
                    });
                };
                let (Some(MacroValue::Array(params)), Some(MacroValue::Array(types))) =
                    (args.get(1), args.get(2))
                else {
                    return Err(MacroError::ContextError {
                        method: method.to_string(),
                        message: "applyTypeParameters expects two arrays".to_string(),
                        location,
                    });
                };
                let params: Option<Vec<TypeId>> = params
                    .read()
                    .iter()
                    .map(|param| {
                        let value = match param {
                            MacroValue::Object(fields) => fields.read().get("t")?.clone(),
                            other => other.clone(),
                        };
                        self.coerce_type_value(&value)
                    })
                    .collect();
                let types: Option<Vec<TypeId>> = types
                    .read()
                    .iter()
                    .map(|t| self.coerce_type_value(t))
                    .collect();
                let (Some(params), Some(types)) = (params, types) else {
                    return Err(MacroError::ContextError {
                        method: method.to_string(),
                        message: "invalid type parameters".to_string(),
                        location,
                    });
                };
                if params.len() != types.len() {
                    return Err(MacroError::ContextError {
                        method: method.to_string(),
                        message: "type parameter count mismatch".to_string(),
                        location,
                    });
                }
                let Some(typer) = self.typer.as_mut() else {
                    return Err(MacroError::NeedsTyper { location });
                };
                Ok(MacroValue::Type(
                    typer.get().apply_type_parameters(id, &params, &types),
                ))
            }
            // `Context.toComplexType(t)` — the syntax form of a type. Built
            // from the type's source spelling, so a plain path converts and
            // anything with parameters, a function arrow or a structure gives
            // null, which the signature already allows.
            "toComplexType" => {
                let id = match args.first() {
                    Some(MacroValue::Type(id)) => *id,
                    Some(MacroValue::Enum(_, _, payload))
                        if matches!(payload.first(), Some(MacroValue::Type(_))) =>
                    {
                        let Some(MacroValue::Type(id)) = payload.first() else {
                            unreachable!()
                        };
                        *id
                    }
                    _ => {
                        return Err(MacroError::ContextError {
                            method: "toComplexType".to_string(),
                            message: "toComplexType expects a Type argument".to_string(),
                            location,
                        });
                    }
                };
                let Some(typer) = self.typer.as_mut() else {
                    return Err(MacroError::NeedsTyper { location });
                };
                let spelling = typer.get().type_display(id);
                // A monomorph has no syntax.
                if spelling.is_empty() || spelling.contains("Unknown<") {
                    return Ok(MacroValue::Null);
                }
                Ok(parse_type_spelling(&spelling)
                    .map(|mut t| {
                        qualify_std_types_module(&mut t);
                        super::expr_adt::complex_type_of(&t)
                    })
                    .unwrap_or(MacroValue::Null))
            }
            // `Context.storeTypedExpr(t)` — hand back the expression `typeExpr`
            // was given. Haxe stores a typed AST and returns a reference to it;
            // re-expanding the source expression is the same thing to every
            // caller that does not inspect the result.
            "storeTypedExpr" | "getTypedExpr" => match args.first() {
                Some(MacroValue::Object(fields)) => match fields.read().get("__source__") {
                    Some(expr @ MacroValue::Expr(_)) => Ok(expr.clone()),
                    _ => Err(MacroError::ContextError {
                        method: "storeTypedExpr".to_string(),
                        message: "storeTypedExpr expects the result of Context.typeExpr"
                            .to_string(),
                        location,
                    }),
                },
                Some(expr @ MacroValue::Expr(_)) => Ok(expr.clone()),
                _ => Err(MacroError::ContextError {
                    method: method.to_string(),
                    message: "Invalid expression".to_string(),
                    location,
                }),
            },
            "getType" => {
                let name = arg_as_string(args, 0, "getType", location)?;
                self.get_type(&name, location)
            }
            // `Context.resolveType(t, pos)` — the type a ComplexType names,
            // resolved through its source spelling like `getType`.
            "resolveType" => {
                let spelling = args
                    .first()
                    .and_then(|v| super::expr_adt::type_of_value(v, parser::Span::default()))
                    .map(|t| {
                        super::printer::Printer::new()
                            .print_complex_type(&super::expr_adt::complex_type_of(&t))
                    })
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| MacroError::ContextError {
                        method: "resolveType".to_string(),
                        message: "resolveType expects a ComplexType".to_string(),
                        location,
                    })?;
                self.get_type(&spelling, location)
            }
            "typeof" => {
                if let Some(expr) = args
                    .first()
                    .and_then(|value| super::expr_adt::try_expr_of(value, parser::Span::default()))
                {
                    self.typeof_expr(&expr, location)
                } else {
                    Err(MacroError::ContextError {
                        method: "typeof".to_string(),
                        message: "typeof expects an Expr argument".to_string(),
                        location,
                    })
                }
            }
            "typeExpr" => {
                if let Some(expr) = args
                    .first()
                    .and_then(|value| super::expr_adt::try_expr_of(value, parser::Span::default()))
                {
                    self.type_expr(&expr, location)
                } else {
                    Err(MacroError::ContextError {
                        method: "typeExpr".to_string(),
                        message: "typeExpr expects an Expr argument".to_string(),
                        location,
                    })
                }
            }
            "makeMonomorph" => {
                let Some(typer) = self.typer.as_mut() else {
                    return Err(MacroError::NeedsTyper { location });
                };
                let id = typer.get().fresh_monomorph();
                self.monomorphs.insert(id);
                Ok(MacroValue::Type(id))
            }
            "unify" => {
                if self.typer.is_none() {
                    return Err(MacroError::NeedsTyper { location });
                }
                let (Some(first), Some(second)) = (args.first().cloned(), args.get(1).cloned())
                else {
                    return Err(MacroError::ContextError {
                        method: "unify".to_string(),
                        message: "unify expects two Type arguments".to_string(),
                        location,
                    });
                };
                let (Some(a), Some(b)) = (
                    self.coerce_type_value(&first),
                    self.coerce_type_value(&second),
                ) else {
                    return Err(MacroError::ContextError {
                        method: "unify".to_string(),
                        message: "unify expects two Type arguments".to_string(),
                        location,
                    });
                };
                let Some(typer) = self.typer.as_mut() else {
                    return Err(MacroError::NeedsTyper { location });
                };
                let ok = typer
                    .get()
                    .unify_types(a, b, &self.monomorphs, &mut self.mono_bindings);
                Ok(MacroValue::Bool(ok))
            }
            "parse" => {
                let code = arg_as_string(args, 0, "parse", location)?;
                self.parse(&code, location)
            }
            // The string is `pos`'s file from `pos.min` on, so the expression
            // spans its own range there.
            "parseInlineString" => {
                let code = arg_as_string(args, 0, "parseInlineString", location)?;
                let pos = arg_as_position(args, 1).unwrap_or(location);
                let mut parsed = self.parse(&code, location)?;
                if let MacroValue::Expr(expr) = &mut parsed {
                    let file_base = match named_file(pos.file_id) {
                        Some((name, contents)) => {
                            // Unregistered, the parsed string is all there is of it.
                            if contents.is_none() {
                                register_file_contents(&name, &code);
                            }
                            let file = (pos.file_id - super::errors::NAMED_FILE_ID) as usize;
                            super::errors::NAMED_FILE_SPAN + (file << 32)
                        }
                        None => 0,
                    };
                    let base = file_base + pos.byte_offset as usize;
                    let expr = Arc::make_mut(expr);
                    let start = expr.span.start.saturating_sub(PARSE_PREFIX.len());
                    let end = expr.span.end.saturating_sub(PARSE_PREFIX.len());
                    expr.span = parser::Span::new(base + start, base + end);
                }
                Ok(parsed)
            }
            "registerFileContents" => {
                let file = arg_as_string(args, 0, "registerFileContents", location)?;
                let content = arg_as_string(args, 1, "registerFileContents", location)?;
                register_file_contents(&file, &content);
                Ok(MacroValue::Null)
            }
            "makeExpr" => {
                if let Some(val) = args.first() {
                    self.make_expr(val, location)
                } else {
                    Ok(MacroValue::Null)
                }
            }
            "getBuildFields" => self.get_build_fields(location),
            // Register by compiler phase; output callbacks do not run during analysis.
            "onAfterTyping" | "onGenerate" | "onAfterGenerate" => {
                if let Some(callback) = args.first() {
                    self.hooks.push((method.to_string(), callback.clone()));
                }
                Ok(MacroValue::Null)
            }
            "defineType" => {
                // Extract type definition from MacroValue::Object
                let type_def = value_to_defined_type(args.first(), location)?;
                self.define_type(type_def, location)
            }
            // `Context.defineModule(path, types)`: the module's `TDField`
            // entries become statics of a class named after the module, or
            // `<Module>_Fields_` beside a type of that name.
            "defineModule" => {
                let path = arg_as_string(args, 0, "defineModule", location)?;
                let mut pack: Vec<String> = path.split('.').map(str::to_string).collect();
                let module = pack.pop().unwrap_or_default();
                let types = match args.get(1) {
                    Some(MacroValue::Array(types)) => types.read(),
                    _ => Default::default(),
                };
                let types = types.as_slice();
                let mut statics = Vec::new();
                let mut module_type = false;
                for value in types {
                    let mut defined = value_to_defined_type(Some(value), location)?;
                    if is_module_field(value) {
                        statics.append(&mut defined.field_values);
                        continue;
                    }
                    if defined.pack.is_empty() {
                        defined.pack = pack.clone();
                    }
                    module_type |= defined.name == module;
                    self.define_type(defined, location)?;
                }
                if !statics.is_empty() {
                    let module = DefinedType {
                        pack,
                        name: if module_type {
                            format!("{module}_Fields_")
                        } else {
                            module
                        },
                        kind: DefinedTypeKind::Class,
                        fields: statics.iter().filter_map(value_to_build_field).collect(),
                        field_values: statics,
                        type_params: Vec::new(),
                        superclass: None,
                        interfaces: Vec::new(),
                        pos: location,
                    };
                    self.define_type(module, location)?;
                }
                Ok(MacroValue::Null)
            }
            "getPosInfos" => {
                if let Some(MacroValue::Position(pos)) = args.first() {
                    Ok(self.get_pos_infos(pos))
                } else {
                    Ok(self.get_pos_infos(&SourceLocation::unknown()))
                }
            }
            "makePosition" => {
                if let Some(val) = args.first() {
                    self.make_position(val)
                } else {
                    Ok(MacroValue::Position(SourceLocation::unknown()))
                }
            }
            _ => Err(MacroError::ContextError {
                method: method.to_string(),
                message: format!("unknown Context method: '{}'", method),
                location,
            }),
        }
    }

    /// Take all collected diagnostics (draining the internal list)
    pub fn take_diagnostics(&mut self) -> Vec<MacroDiagnostic> {
        std::mem::take(&mut self.diagnostics)
    }

    /// Take the registered generation hooks (draining the internal list)
    pub fn take_hooks(&mut self) -> Vec<(String, MacroValue)> {
        std::mem::take(&mut self.hooks)
    }

    /// Take all defined types (draining the internal list)
    pub fn take_defined_types(&mut self) -> Vec<DefinedType> {
        std::mem::take(&mut self.defined_types)
    }

    /// Take the modified build fields (if any)
    pub fn take_build_fields(&mut self) -> Option<Vec<BuildField>> {
        self.build_fields.take()
    }
}

impl Default for MacroContext {
    fn default() -> Self {
        Self::new()
    }
}

// ==========================================================
// Helper functions
// ==========================================================

/// Extract a string argument from the args list
fn arg_as_string(
    args: &[MacroValue],
    index: usize,
    method: &str,
    location: SourceLocation,
) -> Result<String, MacroError> {
    match args.get(index) {
        Some(MacroValue::String(s)) => Ok(s.to_string()),
        Some(other) => Ok(other.to_display_string()),
        None => Err(MacroError::ContextError {
            method: method.to_string(),
            message: format!("missing argument {} for Context.{}()", index, method),
            location,
        }),
    }
}

/// Extract a position argument from the args list
fn arg_as_position(args: &[MacroValue], index: usize) -> Option<SourceLocation> {
    match args.get(index) {
        Some(MacroValue::Position(pos)) => Some(*pos),
        _ => None,
    }
}

/// Convert a BuildField to a MacroValue (Object representation)
///
/// Matches the `haxe.macro.Expr.Field` structure.
fn build_field_to_value(field: &BuildField) -> MacroValue {
    let mut obj = ObjectFields::new();
    obj.insert(
        "name".to_string(),
        MacroValue::String(Arc::from(field.name.as_str())),
    );
    obj.insert("pos".to_string(), MacroValue::Position(field.pos));

    // Access modifiers
    let access: Vec<MacroValue> = field
        .access
        .iter()
        .map(|a| MacroValue::String(Arc::from(format!("{:?}", a).as_str())))
        .collect();
    obj.insert("access".to_string(), MacroValue::array(access));

    // Kind
    let kind_value = match &field.kind {
        BuildFieldKind::Var { type_hint, expr } => {
            let mut kind_obj = ObjectFields::new();
            kind_obj.insert("kind".to_string(), MacroValue::String(Arc::from("FVar")));
            let type_val = match type_hint {
                Some(t) => super::expr_adt::complex_type_of(t),
                None => MacroValue::Null,
            };
            let expr_val = match expr {
                Some(e) => MacroValue::Expr(Arc::from(e.as_ref().clone())),
                None => MacroValue::Null,
            };
            kind_obj.insert("type".to_string(), type_val.clone());
            kind_obj.insert("expr".to_string(), expr_val.clone());
            // Positional `__args__` array so enum-pattern matchers
            // (`switch f.kind { case FVar(t, _): ... }`) can bind the
            // constructor's positional args by index. Mirrors
            // `haxe.macro.Expr.FieldType.FVar(t:ComplexType, e:Expr)`.
            kind_obj.insert(
                "__args__".to_string(),
                MacroValue::array(vec![type_val, expr_val]),
            );
            MacroValue::object(kind_obj)
        }
        BuildFieldKind::Function {
            params,
            return_type,
            body,
        } => {
            let mut kind_obj = ObjectFields::new();
            kind_obj.insert("kind".to_string(), MacroValue::String(Arc::from("FFun")));
            kind_obj.insert(
                "args".to_string(),
                MacroValue::array(params.iter().map(super::expr_adt::arg_value).collect()),
            );
            if let Some(rt) = return_type {
                kind_obj.insert("ret".to_string(), super::expr_adt::complex_type_of(rt));
            }
            if let Some(b) = body {
                kind_obj.insert(
                    "expr".to_string(),
                    MacroValue::Expr(Arc::from(b.as_ref().clone())),
                );
            }
            MacroValue::object(kind_obj)
        }
        BuildFieldKind::Property {
            get,
            set,
            type_hint,
            expr,
        } => {
            let mut kind_obj = ObjectFields::new();
            kind_obj.insert("kind".to_string(), MacroValue::String(Arc::from("FProp")));
            kind_obj.insert(
                "get".to_string(),
                MacroValue::String(Arc::from(get.as_str())),
            );
            kind_obj.insert(
                "set".to_string(),
                MacroValue::String(Arc::from(set.as_str())),
            );
            if let Some(t) = type_hint {
                kind_obj.insert("type".to_string(), super::expr_adt::complex_type_of(t));
            }
            let expr = expr
                .as_ref()
                .map(|e| MacroValue::Expr(Arc::new((**e).clone())))
                .unwrap_or(MacroValue::Null);
            kind_obj.insert("expr".into(), expr.clone());
            kind_obj.insert(
                "__args__".into(),
                MacroValue::array(vec![
                    MacroValue::from_string(get.clone()),
                    MacroValue::from_string(set.clone()),
                    type_hint
                        .as_ref()
                        .map(super::expr_adt::complex_type_of)
                        .unwrap_or(MacroValue::Null),
                    expr,
                ]),
            );
            MacroValue::object(kind_obj)
        }
    };
    obj.insert("kind".to_string(), kind_value);

    // Documentation
    if let Some(doc) = &field.doc {
        obj.insert(
            "doc".to_string(),
            MacroValue::String(Arc::from(doc.as_str())),
        );
    }

    // Metadata
    let meta: Vec<MacroValue> = field
        .meta
        .iter()
        .map(|m| {
            let mut meta_obj = ObjectFields::new();
            meta_obj.insert(
                "name".to_string(),
                MacroValue::String(Arc::from(m.name.as_str())),
            );
            meta_obj.insert("params".to_string(), MacroValue::array(m.params.clone()));
            meta_obj.insert("pos".to_string(), MacroValue::Position(m.pos));
            MacroValue::object(meta_obj)
        })
        .collect();
    obj.insert("meta".to_string(), MacroValue::array(meta));

    MacroValue::object(obj)
}

/// The types `StdTypes.hx` declares. Their module is not named after them.
const STD_TYPES_MODULE: [&str; 10] = [
    "Void",
    "Float",
    "Int",
    "Null",
    "Bool",
    "Iterator",
    "Iterable",
    "KeyValueIterator",
    "KeyValueIterable",
    "ArrayAccess",
];

/// A type declared in a module of another name has the module as its path
/// `name` and itself as `sub`, as Haxe's `toComplexType` builds it:
/// `Int` is `StdTypes.Int`.
fn qualify_std_types_module(t: &mut parser::Type) {
    use parser::Type;
    match t {
        Type::Path { path, params, .. } => {
            if path.package.is_empty()
                && path.sub.is_none()
                && STD_TYPES_MODULE.contains(&path.name.as_str())
            {
                path.sub = Some(std::mem::replace(&mut path.name, "StdTypes".to_string()));
            }
            params.iter_mut().for_each(qualify_std_types_module);
        }
        Type::Function { params, ret, .. } => {
            params.iter_mut().for_each(qualify_std_types_module);
            qualify_std_types_module(ret);
        }
        Type::Anonymous { fields, .. } => {
            for field in fields {
                qualify_std_types_module(&mut field.type_hint);
            }
        }
        Type::Optional { inner, .. }
        | Type::Parenthesis { inner, .. }
        | Type::Named { inner, .. } => qualify_std_types_module(inner),
        Type::Intersection { left, right, .. } => {
            qualify_std_types_module(left);
            qualify_std_types_module(right);
        }
        Type::Wildcard { .. } | Type::Const { .. } => {}
    }
}

/// A type spelled as Haxe source, parsed back to its syntax.
fn parse_type_spelling(spelling: &str) -> Option<parser::Type> {
    let wrapper = format!("class __MacroType__ {{ static var __t__ : {}; }}", spelling);
    let file = parser::parse_haxe_file("__macro_type__", &wrapper, false).ok()?;
    let parser::TypeDeclaration::Class(class) = file.declarations.first()? else {
        return None;
    };
    match &class.fields.first()?.kind {
        parser::ClassFieldKind::Var { type_hint, .. } => type_hint.clone(),
        _ => None,
    }
}

/// Extract the body expression from a parsed wrapper file
fn extract_body_expr(file: &HaxeFile) -> Option<parser::Expr> {
    if let Some(decl) = file.declarations.first() {
        if let parser::TypeDeclaration::Class(class) = decl {
            for field in &class.fields {
                if let parser::ClassFieldKind::Function(func) = &field.kind {
                    if let Some(body) = &func.body {
                        // The body is a Block; extract the first statement's expression
                        if let parser::ExprKind::Block(stmts) = &body.kind {
                            if let Some(parser::BlockElement::Expr(first)) = stmts.first() {
                                return Some(first.clone());
                            }
                        }
                        return Some((**body).clone());
                    }
                }
            }
        }
    }
    None
}

/// What `Context.parse` wraps its code in; the code starts right after it.
const PARSE_PREFIX: &str = "class __MacroParse__ { static function __parse__() { ";

#[derive(Default)]
struct NamedFiles {
    entries: Vec<(String, Option<Arc<str>>)>,
    indices: std::collections::HashMap<String, usize>,
}

thread_local! {
    /// Stable source IDs and any contents registered by macros.
    static NAMED_FILES: RefCell<NamedFiles> = RefCell::new(NamedFiles::default());
}

/// The `file_id` of a position in the file `name`, adding it when new. A
/// speculation never adds one: the ids are handed out in the order the
/// sequential run meets the names.
pub(crate) fn named_file_id(name: &str) -> u32 {
    NAMED_FILES.with_borrow_mut(|files| {
        let index = match files.indices.get(name).copied() {
            Some(index) => index,
            None if super::parallel::refuse() => 0,
            None => {
                let index = files.entries.len();
                files.entries.push((name.to_string(), None));
                files.indices.insert(name.to_string(), index);
                index
            }
        };
        super::errors::NAMED_FILE_ID + index as u32
    })
}

pub(crate) fn position_span(value: &MacroValue) -> Option<parser::Span> {
    let MacroValue::Position(position) = value.underlying() else {
        return None;
    };
    Some(parser::Span::new(
        position.byte_offset as usize,
        if position.file_id >= super::errors::NAMED_FILE_ID {
            position.column as usize
        } else {
            position.byte_offset as usize + 1
        },
    ))
}

pub(crate) fn source_position(file: &str, span: parser::Span) -> SourceLocation {
    if span.start >= super::errors::NAMED_FILE_SPAN {
        return super::errors::span_to_location(span);
    }
    SourceLocation::new(named_file_id(file), 0, span.end as u32, span.start as u32)
}

/// `Context.registerFileContents`: the text positions in `name` find lines in.
pub(crate) fn register_file_contents(name: &str, contents: &str) {
    let index = (named_file_id(name) - super::errors::NAMED_FILE_ID) as usize;
    NAMED_FILES.with_borrow_mut(|files| files.entries[index].1 = Some(Arc::from(contents)));
}

/// `Context.containsDisplayPosition`: whether the display cursor lies within
/// `pos`, ends included.
fn contains_display_position(pos: &MacroValue) -> bool {
    let MacroValue::Position(pos) = pos.underlying() else {
        return false;
    };
    let Some(cursor) = super::display::cursor() else {
        return false;
    };
    let Some((name, _)) = named_file(pos.file_id) else {
        return false;
    };
    if !cursor.is_in(&name) {
        return false;
    }
    let at = named_file_source(pos.file_id)
        .map_or(cursor.offset, |text| byte_offset(&text, cursor.offset));
    pos.byte_offset <= at && at <= pos.column
}

/// `Compiler.getDisplayPos`: the display cursor's file and character offset.
pub(crate) fn display_pos_value() -> MacroValue {
    match super::display::cursor() {
        Some(cursor) => MacroValue::object(ObjectFields::from([
            ("file".to_string(), MacroValue::from_str(&cursor.file)),
            ("pos".to_string(), MacroValue::Int(cursor.offset as i64)),
        ])),
        None => MacroValue::Null,
    }
}

/// The name and registered contents of a named-file position's file.
pub(crate) fn named_file(file_id: u32) -> Option<(String, Option<Arc<str>>)> {
    let index = file_id.checked_sub(super::errors::NAMED_FILE_ID)? as usize;
    NAMED_FILES
        .with_borrow(|files| files.entries.get(index).cloned())
        .or_else(|| super::transaction::tentative_file(file_id))
}

/// How many files have a position id.
pub(crate) fn named_files_len() -> usize {
    NAMED_FILES.with_borrow(|files| files.entries.len())
}

/// The position id of `name` if it has one, without giving it one.
pub(crate) fn known_file_id(name: &str) -> Option<u32> {
    NAMED_FILES.with_borrow(|files| {
        files
            .indices
            .get(name)
            .map(|index| super::errors::NAMED_FILE_ID + *index as u32)
    })
}

/// Every file that has a position id, in id order.
pub(crate) fn named_files_snapshot() -> Vec<(String, Option<Arc<str>>)> {
    NAMED_FILES.with_borrow(|files| files.entries.clone())
}

/// Gives this thread exactly the files `entries` have ids for, in order, unless
/// it already has them from that very list.
pub(crate) fn install_named_files(entries: &Arc<Vec<(String, Option<Arc<str>>)>>) {
    thread_local! {
        static INSTALLED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    let list = Arc::as_ptr(entries) as usize;
    if INSTALLED.get() == list {
        return;
    }
    INSTALLED.set(list);
    NAMED_FILES.with_borrow_mut(|files| {
        files.entries.clear();
        files.indices.clear();
        for (name, contents) in entries.iter() {
            let index = files.entries.len();
            files.entries.push((name.clone(), contents.clone()));
            files.indices.insert(name.clone(), index);
        }
    });
}

/// Gives `name` its position id and its contents, as a macro that made a
/// position in it would have.
pub(crate) fn register_named_file(name: &str, contents: Option<Arc<str>>) {
    let index = (named_file_id(name) - super::errors::NAMED_FILE_ID) as usize;
    NAMED_FILES.with_borrow_mut(|files| {
        if files.entries[index].1.is_none() {
            files.entries[index].1 = contents;
        }
    });
}

/// The offset in bytes of the character `character` of `text`.
pub(crate) fn text_byte_offset(text: &str, character: u32) -> u32 {
    byte_offset(text, character)
}

fn named_file_source(file_id: u32) -> Option<Arc<str>> {
    let (name, contents) = named_file(file_id)?;
    if contents.is_some() {
        return contents;
    }
    let text: Arc<str> = std::fs::read_to_string(name).ok()?.into();
    let index = (file_id - super::errors::NAMED_FILE_ID) as usize;
    NAMED_FILES.with_borrow_mut(|files| files.entries[index].1 = Some(text.clone()));
    Some(text)
}

// Macro API offsets count characters; parser and editor spans count UTF-8 bytes.
fn character_offset(text: &str, byte: u32) -> u32 {
    let within = (byte as usize).min(text.len());
    (text
        .char_indices()
        .take_while(|(at, _)| *at < within)
        .count()
        + (byte as usize).saturating_sub(text.len())) as u32
}

fn byte_offset(text: &str, character: u32) -> u32 {
    let mut count = 0;
    for (byte, _) in text.char_indices() {
        if count == character {
            return byte as u32;
        }
        count += 1;
    }
    text.len() as u32 + character.saturating_sub(count)
}

/// `Std.string` of a named-file position, printed as Haxe prints one:
/// `#pos(file:line: characters a-b)`, or `lines a-b` when it spans lines.
pub(crate) fn named_position_string(pos: &SourceLocation) -> Option<String> {
    let (name, _) = named_file(pos.file_id)?;
    let contents = named_file_source(pos.file_id);
    let text = contents.as_deref().unwrap_or("");
    let before = |at: u32| &text.as_bytes()[..(at as usize).min(text.len())];
    let line = |at| 1 + before(at).iter().filter(|b| **b == b'\n').count();
    let column = |at: u32| {
        let line_start = before(at)
            .iter()
            .rposition(|b| *b == b'\n')
            .map_or(0, |i| i + 1);
        character_offset(text, at) - character_offset(text, line_start as u32) + 1
    };
    let (min, max) = (pos.byte_offset, pos.column);
    let (first, last) = (line(min), line(max));
    Some(if first != last {
        format!("#pos({name}:{first}: lines {first}-{last})")
    } else if min == max {
        format!("#pos({name}:{first}: character {})", column(min))
    } else {
        format!(
            "#pos({name}:{first}: characters {}-{})",
            column(min),
            column(max)
        )
    })
}

/// Whether a type definition value is a module-level field (`TDField`).
fn is_module_field(value: &MacroValue) -> bool {
    matches!(value, MacroValue::Object(obj)
        if matches!(obj.read().get("kind"), Some(MacroValue::Enum(_, variant, _)) if &**variant == "TDField"))
}

/// Convert a MacroValue (Object) to a DefinedType
fn value_to_defined_type(
    value: Option<&MacroValue>,
    location: SourceLocation,
) -> Result<DefinedType, MacroError> {
    let obj = match value {
        Some(MacroValue::Object(o)) => o.read(),
        _ => {
            return Err(MacroError::ContextError {
                method: "defineType".to_string(),
                message: "defineType expects an object argument".to_string(),
                location,
            });
        }
    };

    let name = obj
        .get("name")
        .and_then(|v| v.as_string())
        .unwrap_or("")
        .to_string();

    let pack = match obj.get("pack") {
        Some(MacroValue::Array(arr)) => arr
            .read()
            .iter()
            .filter_map(|v| v.as_string().map(String::from))
            .collect(),
        _ => Vec::new(),
    };

    // `TDClass(..)`/`TDStructure` values, or the older string spelling.
    let kind_str = match obj.get("kind") {
        Some(MacroValue::Enum(_, variant, _)) => match &**variant {
            "TDEnum" => "enum",
            "TDAlias" => "alias",
            "TDStructure" => "typedef",
            _ => "class",
        },
        Some(v) => v.as_string().unwrap_or("class"),
        None => "class",
    };

    let kind = match kind_str {
        "interface" => DefinedTypeKind::Interface,
        "enum" => DefinedTypeKind::Enum,
        "typedef" | "alias" => {
            let target = obj
                .get("target")
                .and_then(|v| v.as_string())
                .unwrap_or("")
                .to_string();
            DefinedTypeKind::TypeAlias { target }
        }
        _ => DefinedTypeKind::Class,
    };

    // Extract fields (simplified — full implementation in Phase 6)
    let field_values: Vec<MacroValue> = match obj.get("kind") {
        // `TDField(kind, ?access)`: a module-level field, kept as a public
        // static of the same name on the type standing for its module.
        Some(MacroValue::Enum(_, variant, payload)) if &**variant == "TDField" => {
            let mut access = vec![
                MacroValue::from_str("Public"),
                MacroValue::from_str("Static"),
            ];
            if let Some(MacroValue::Array(extra)) = payload.get(1) {
                access.extend(extra.read().iter().cloned());
            }
            let mut field = ObjectFields::new();
            field.insert("name".to_string(), MacroValue::from_str(&name));
            field.insert(
                "kind".to_string(),
                payload.first().cloned().unwrap_or(MacroValue::Null),
            );
            field.insert("access".to_string(), MacroValue::array(access));
            field.insert("meta".to_string(), MacroValue::array(Vec::new()));
            field.insert("doc".to_string(), MacroValue::Null);
            vec![MacroValue::object(field)]
        }
        _ => match obj.get("fields") {
            Some(MacroValue::Array(arr)) => arr.read().iter().cloned().collect(),
            _ => Vec::new(),
        },
    };
    let fields = field_values
        .iter()
        .filter_map(value_to_build_field)
        .collect();

    let type_params = match obj.get("params") {
        Some(MacroValue::Array(params)) => params
            .read()
            .iter()
            .filter_map(|param| {
                let MacroValue::Object(param) = param else {
                    return None;
                };
                let constraints = match param.read().get("constraints") {
                    Some(MacroValue::Array(types)) => types
                        .read()
                        .iter()
                        .filter_map(|ty| {
                            super::expr_adt::type_of_value(ty, parser::Span::default())
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                Some(parser::TypeParam {
                    name: param.read().get("name")?.as_string()?.to_string(),
                    constraints,
                    variance: parser::Variance::Invariant,
                    meta: Vec::new(),
                    default_type: param
                        .read()
                        .get("defaultType")
                        .and_then(|ty| super::expr_adt::type_of_value(ty, parser::Span::default())),
                    span: parser::Span::default(),
                })
            })
            .collect(),
        _ => Vec::new(),
    };
    // `TDClass(superClass, interfaces, ..)`.
    let (superclass, interfaces) = match obj.get("kind") {
        Some(MacroValue::Enum(_, variant, payload)) if &**variant == "TDClass" => {
            let as_type = |value: &MacroValue| {
                super::expr_adt::type_path_of(value, parser::Span::default()).map(
                    |(path, params)| parser::Type::Path {
                        path,
                        params,
                        span: parser::Span::default(),
                    },
                )
            };
            (
                payload.first().and_then(as_type),
                match payload.get(1) {
                    Some(MacroValue::Array(types)) => {
                        types.read().iter().filter_map(as_type).collect()
                    }
                    _ => Vec::new(),
                },
            )
        }
        _ => (None, Vec::new()),
    };
    Ok(DefinedType {
        pack,
        name,
        kind,
        fields,
        field_values,
        type_params,
        superclass,
        interfaces,
        pos: location,
    })
}

/// Convert a MacroValue to a BuildField (simplified)
fn value_to_build_field(value: &MacroValue) -> Option<BuildField> {
    let obj = match value {
        MacroValue::Object(o) => o,
        _ => return None,
    };

    let name = obj.read().get("name")?.as_string()?.to_string();

    Some(BuildField {
        name,
        kind: BuildFieldKind::Var {
            type_hint: obj
                .read()
                .get("type")
                .and_then(|v| super::expr_adt::type_of_value(v, parser::Span::default())),
            expr: None,
        },
        access: Vec::new(),
        pos: SourceLocation::unknown(),
        doc: obj
            .read()
            .get("doc")
            .and_then(|v| v.as_string())
            .map(String::from),
        meta: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_emits_diagnostic() {
        let mut ctx = MacroContext::new();
        let err = ctx.error("something went wrong", SourceLocation::unknown());
        assert!(matches!(err, MacroError::ContextError { .. }));
        assert_eq!(ctx.diagnostics.len(), 1);
        assert_eq!(ctx.diagnostics[0].severity, MacroSeverity::Error);
        assert_eq!(ctx.diagnostics[0].message, "something went wrong");
    }

    #[test]
    fn test_warning_emits_diagnostic() {
        let mut ctx = MacroContext::new();
        ctx.warning("be careful", SourceLocation::unknown());
        assert_eq!(ctx.diagnostics.len(), 1);
        assert_eq!(ctx.diagnostics[0].severity, MacroSeverity::Warning);
    }

    #[test]
    fn test_info_emits_diagnostic() {
        let mut ctx = MacroContext::new();
        ctx.info("just so you know", SourceLocation::unknown());
        assert_eq!(ctx.diagnostics.len(), 1);
        assert_eq!(ctx.diagnostics[0].severity, MacroSeverity::Info);
    }

    #[test]
    fn test_current_pos() {
        let mut ctx = MacroContext::new();
        let pos = SourceLocation::new(1, 10, 5, 100);
        ctx.set_call_position(pos);
        let result = ctx.current_pos();
        assert!(matches!(result, MacroValue::Position(p) if p == pos));
    }

    #[test]
    fn test_get_local_class() {
        let mut ctx = MacroContext::new();
        assert_eq!(ctx.get_local_class(), MacroValue::Null);

        ctx.current_class = Some("MyClass".to_string());
        // Phase 5.5: getLocalClass now returns a Ref<ClassType>-style
        // Object with a `name` field, instead of a bare String, so build
        // macros can do `Context.getLocalClass().get().name`.
        let cls = ctx.get_local_class();
        match cls {
            MacroValue::Object(obj) => {
                assert_eq!(
                    obj.read().get("name"),
                    Some(&MacroValue::String(Arc::from("MyClass")))
                );
            }
            other => panic!("expected Object, got {:?}", other),
        }
    }

    #[test]
    fn test_defined() {
        let mut ctx = MacroContext::new();
        ctx.defines.insert("debug".to_string(), "1".to_string());

        assert_eq!(ctx.defined("debug"), MacroValue::Bool(true));
        assert_eq!(ctx.defined("release"), MacroValue::Bool(false));
        assert_eq!(
            ctx.defined_value("debug"),
            MacroValue::String(Arc::from("1"))
        );
        assert_eq!(ctx.defined_value("release"), MacroValue::Null);
    }

    #[test]
    fn test_parse() {
        let ctx = MacroContext::new();
        let result = ctx.parse("1 + 2", SourceLocation::unknown());
        assert!(result.is_ok());
        let val = result.unwrap();
        assert!(matches!(val, MacroValue::Expr(_)));
    }

    #[test]
    fn test_make_expr() {
        let ctx = MacroContext::new();
        let result = ctx.make_expr(&MacroValue::Int(42), SourceLocation::unknown());
        assert!(result.is_ok());
        assert!(matches!(result.unwrap(), MacroValue::Expr(_)));
    }

    #[test]
    fn test_get_build_fields_no_context() {
        let ctx = MacroContext::new();
        let result = ctx.get_build_fields(SourceLocation::unknown());
        assert!(result.is_err());
    }

    #[test]
    fn test_get_build_fields_with_context() {
        let mut ctx = MacroContext::new();
        ctx.set_build_class(BuildClassContext {
            class_name: "Test".to_string(),
            qualified_name: "com.Test".to_string(),
            symbol_id: None,
            fields: vec![BuildField {
                name: "x".to_string(),
                kind: BuildFieldKind::Var {
                    type_hint: Some(parser::Type::Path {
                        path: parser::TypePath {
                            package: Vec::new(),
                            name: "Int".into(),
                            sub: None,
                        },
                        params: Vec::new(),
                        span: parser::Span::default(),
                    }),
                    expr: None,
                },
                access: vec![FieldAccess::Public],
                pos: SourceLocation::unknown(),
                doc: None,
                meta: Vec::new(),
            }],
            pack: vec!["com".to_string()],
            source_file: None,
        });

        let result = ctx.get_build_fields(SourceLocation::unknown());
        assert!(result.is_ok());
        if let MacroValue::Array(fields) = result.unwrap() {
            assert_eq!(fields.read().len(), 1);
        } else {
            panic!("expected array");
        }
    }

    #[test]
    fn test_define_type() {
        let mut ctx = MacroContext::new();
        let td = DefinedType {
            pack: vec!["com".to_string(), "test".to_string()],
            name: "Generated".to_string(),
            kind: DefinedTypeKind::Class,
            fields: Vec::new(),
            field_values: Vec::new(),
            type_params: Vec::new(),
            superclass: None,
            interfaces: Vec::new(),
            pos: SourceLocation::unknown(),
        };
        let result = ctx.define_type(td, SourceLocation::unknown());
        assert!(result.is_ok());
        assert_eq!(ctx.defined_types.len(), 1);
    }

    #[test]
    fn test_define_type_duplicate() {
        let mut ctx = MacroContext::new();
        let td = DefinedType {
            pack: vec!["com".to_string()],
            name: "Foo".to_string(),
            kind: DefinedTypeKind::Class,
            fields: Vec::new(),
            field_values: Vec::new(),
            type_params: Vec::new(),
            superclass: None,
            interfaces: Vec::new(),
            pos: SourceLocation::unknown(),
        };
        ctx.define_type(td.clone(), SourceLocation::unknown())
            .unwrap();
        let result = ctx.define_type(td, SourceLocation::unknown());
        assert!(result.is_err());
    }

    #[test]
    fn test_dispatch_error() {
        let mut ctx = MacroContext::new();
        let result = ctx.dispatch(
            "error",
            &[MacroValue::String(Arc::from("test error"))],
            SourceLocation::unknown(),
        );
        assert!(result.is_err());
        assert_eq!(ctx.diagnostics.len(), 1);
    }

    #[test]
    fn test_dispatch_warning() {
        let mut ctx = MacroContext::new();
        let result = ctx.dispatch(
            "warning",
            &[MacroValue::String(Arc::from("test warning"))],
            SourceLocation::unknown(),
        );
        assert!(result.is_ok());
        assert_eq!(ctx.diagnostics.len(), 1);
    }

    #[test]
    fn test_dispatch_defined() {
        let mut ctx = MacroContext::new();
        ctx.defines.insert("debug".to_string(), "1".to_string());
        let result = ctx.dispatch(
            "defined",
            &[MacroValue::String(Arc::from("debug"))],
            SourceLocation::unknown(),
        );
        assert_eq!(result.unwrap(), MacroValue::Bool(true));
    }

    #[test]
    fn test_dispatch_unknown_method() {
        let mut ctx = MacroContext::new();
        let result = ctx.dispatch("nonexistent", &[], SourceLocation::unknown());
        assert!(result.is_err());
    }

    #[test]
    fn test_take_diagnostics() {
        let mut ctx = MacroContext::new();
        ctx.warning("a", SourceLocation::unknown());
        ctx.info("b", SourceLocation::unknown());
        let diags = ctx.take_diagnostics();
        assert_eq!(diags.len(), 2);
        assert!(ctx.diagnostics.is_empty());
    }

    #[test]
    fn test_get_pos_infos() {
        let ctx = MacroContext::new();
        let pos = SourceLocation::new(5, 10, 3, 42);
        let result = ctx.get_pos_infos(&pos);
        if let MacroValue::Object(obj) = result {
            assert_eq!(obj.read().get("file"), Some(&MacroValue::Int(5)));
            assert_eq!(obj.read().get("min"), Some(&MacroValue::Int(42)));
        } else {
            panic!("expected object");
        }
    }

    #[test]
    fn named_positions_round_trip_character_offsets_over_utf8_source() {
        let file = "unicode-position-boundary.hx";
        register_file_contents(file, "λ😀<widget/>");
        let position = source_position(file, parser::Span::new(6, 15));
        let context = MacroContext::new();
        let info = context.get_pos_infos(&position);
        let MacroValue::Object(fields) = &info else {
            panic!("position info")
        };
        assert_eq!(fields.read().get("min"), Some(&MacroValue::Int(2)));
        assert_eq!(fields.read().get("max"), Some(&MacroValue::Int(11)));
        let MacroValue::Position(restored) = context.make_position(&info).unwrap() else {
            panic!("position")
        };
        assert_eq!(restored, position);
        assert_eq!(
            named_position_string(&position).unwrap(),
            "#pos(unicode-position-boundary.hx:1: characters 3-12)"
        );
        assert_eq!(character_offset("λ😀", 8), 4);
        assert_eq!(byte_offset("λ😀", 4), 8);
    }

    #[test]
    fn test_make_position() {
        let ctx = MacroContext::new();
        let mut info = ObjectFields::new();
        info.insert("file".to_string(), MacroValue::Int(3));
        info.insert("min".to_string(), MacroValue::Int(100));
        info.insert("max".to_string(), MacroValue::Int(200));
        let result = ctx.make_position(&MacroValue::object(info));
        assert!(result.is_ok());
        if let MacroValue::Position(pos) = result.unwrap() {
            assert_eq!(pos.file_id, 3);
            assert_eq!(pos.byte_offset, 100);
        } else {
            panic!("expected position");
        }
    }
}
