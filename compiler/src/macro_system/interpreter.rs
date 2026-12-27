//! Tree-walking interpreter for Haxe macro function bodies.
//!
//! Evaluates Haxe expressions at compile time, producing MacroValue results.
//! The interpreter handles:
//! - Literals, variables, assignments
//! - Binary/unary operations
//! - Control flow (if/else, switch, for, while, return, break, continue)
//! - Function calls (including macro-to-macro calls)
//! - Field access, array indexing, object construction
//! - Built-in functions (trace, Std.string, etc.)

use super::ast_bridge::{self, span_to_location};
use super::bytecode::{BytecodeCompiler, InlineMethod, MacroVm};
use super::class_registry::{ClassRegistry, MethodInfo, typed_members_of};
use super::environment::Environment;
use super::errors::MacroError;
use super::object_fields::FieldCache;
use super::registry::MacroRegistry;
use super::reification::ReificationEngine;
use super::value::{MacroFunction, MacroParam, MacroValue, ObjectFields, Primitive, Shared};
use crate::tast::SourceLocation;
mod abstract_runtime;
mod host_path;
pub(crate) mod host_std;
mod morsel;
mod regular_expressions;
mod system;
mod vm_host;

use parser::{AssignOp, BinaryOp, Expr, ExprKind, Span, UnaryOp};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Maximum call depth for macro function calls
const DEFAULT_MAX_CALL_DEPTH: usize = 256;
/// Idle VMs kept between calls; a recursion deeper than this builds the rest afresh.
const MAX_IDLE_VMS: usize = 64;

/// `RAYZOR_MACRO_VM_TRACE=1` logs every bytecode decision to stderr; it changes no behaviour.
fn vm_trace(event: &str, name: &str, detail: &str) {
    if vm_trace_on() {
        eprintln!("macro-vm {event} {name} {detail}");
    }
}

fn vm_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_MACRO_VM_TRACE").is_some())
}

/// Decides when a function body is compiled to bytecode.
///
/// A body is compiled once it has been called `threshold` times; 0 compiles it
/// before its first call.
struct MorselScheduler {
    threshold: u32,
}

/// Where a function body stands in the scheduler.
enum BodyTier {
    /// Calls run on the interpreter so far.
    Cold(u32),
    Compiled(Arc<super::bytecode::Chunk>),
    /// The compiler could not express the body.
    Interpreted,
}

/// A body's tier. The entry keeps the body, so its address names nothing else.
struct TieredBody {
    _body: Arc<Expr>,
    tier: BodyTier,
}

/// What a `Class.member` read means where it is written.
enum FieldSite {
    /// The path names a runtime class.
    Class(String),
    /// A static variable of the class.
    Static(Arc<StaticSlot>),
    /// A constructor, without arguments, of the enum with this name.
    Constant(String),
    /// Neither: the value of the first part has the member.
    Value,
    /// Resolved the long way on every read.
    Unmemoized,
}

/// A `FieldSite` with what it was decided against. The address of the
/// expression only finds the entry; the rest must match for it to apply.
struct FieldSiteEntry {
    imports: Arc<BTreeMap<String, String>>,
    owner: String,
    class: String,
    field: String,
    site: Arc<FieldSite>,
}

/// A class's static variable, resolved once.
struct StaticSlot {
    qualified: String,
    /// The key of its value among the registry's statics.
    key: String,
    init: Arc<Expr>,
    /// The imports and source file of the declaring class.
    scope: Option<(Arc<BTreeMap<String, String>>, Arc<str>)>,
    hint: Option<parser::Type>,
}

/// A declared method with its call-time forms built once.
struct PreparedMethod {
    name: String,
    /// The declaring class's scope; none when the registry does not hold it.
    class: Option<Arc<PreparedClass>>,
    params: Vec<MacroParam>,
    body: Arc<Expr>,
    return_type: Option<parser::Type>,
    return_primitive: Option<Primitive>,
    /// How few and how many arguments a call may give.
    required: usize,
    max_args: Option<usize>,
    /// The bytecode of `body`, once it has been compiled.
    chunk: std::sync::OnceLock<Arc<super::bytecode::Chunk>>,
}

impl PreparedMethod {
    /// Whether a call with `given` arguments fits the parameters.
    fn fits(&self, given: usize) -> bool {
        given >= self.required && self.max_args.is_none_or(|most| given <= most)
    }
}

struct PreparedClass {
    owner: Arc<str>,
    imports: Arc<BTreeMap<String, String>>,
    source_file: Arc<str>,
}

/// Where a call from compiled code to a sibling method went, for the call
/// site; valid under the class and import scope it was resolved in, and for
/// instances of the class it was resolved for.
struct SiblingCall {
    /// Keeps the call site's syntax alive, so its address names this site only.
    _site: Arc<Expr>,
    method: Arc<PreparedMethod>,
    /// Whether the method is an instance method, which runs on the caller's `this`.
    instance: bool,
    /// The class of the caller's `this`; none for a caller without one.
    this_class: Option<Arc<str>>,
    /// Whether the method's class, imports and source file are the caller's.
    same_class: bool,
    owner: Arc<str>,
    imports: Arc<BTreeMap<String, String>>,
}

/// Where a method call from compiled code on an instance of a class went, for
/// the call site; valid for instances of the class it was resolved for.
struct ObjectCall {
    class: Arc<str>,
    method: Arc<PreparedMethod>,
}

/// The method a resolved call reached, and whether it ran on an instance.
type Reached = (Arc<PreparedMethod>, bool);

/// Armed while a call from compiled code is resolved, to learn the method it reaches.
struct Record {
    name: String,
    depth: usize,
    target: Arc<std::sync::Mutex<Option<Reached>>>,
}

/// Cached data extracted from ClassRegistry for a user-defined class.
/// Avoids re-cloning instance_vars, constructor body, and params on every `new`.
struct CachedClassData {
    qualified_name: String,
    instance_vars: Vec<(String, Option<Arc<Expr>>)>,
    constructor: Option<(Arc<Expr>, Vec<parser::FunctionParam>)>,
}

/// The stack of a worker thread; macro code recurses.
const WORKER_STACK: usize = 64 << 20;

/// The program a [`MacroInterpreter`] runs, ready to start another one on a
/// worker thread.
#[derive(Clone)]
pub(crate) struct ForkSeed {
    registry: MacroRegistry,
    import_map: Arc<BTreeMap<String, String>>,
    class_registry: Option<Arc<ClassRegistry>>,
    compiler_defines: BTreeMap<String, String>,
    source_file: Option<Arc<str>>,
    local_imports: Vec<parser::Import>,
    local_class: Option<String>,
    macro_class_stack: Vec<Arc<str>>,
    threshold: Option<u32>,
    deadline: Option<std::time::Instant>,
    /// The files that have position ids, which positions the worker makes name.
    named_files: Arc<Vec<(String, Option<Arc<str>>)>>,
}

impl ForkSeed {
    /// An interpreter for the calling thread, with the seed's program and the
    /// seeding thread's time limit. It has no macro context.
    pub(crate) fn interpreter(&self) -> MacroInterpreter {
        let mut interpreter = MacroInterpreter::new(self.registry.clone());
        interpreter.import_map = Arc::clone(&self.import_map);
        interpreter.class_registry = self.class_registry.clone();
        interpreter.compiler_defines = self.compiler_defines.clone();
        interpreter.source_file = self.source_file.clone();
        interpreter.local_imports = self.local_imports.clone();
        interpreter.local_class = self.local_class.clone();
        interpreter.macro_class_stack = self.macro_class_stack.clone();
        interpreter.scheduler = self
            .threshold
            .map(|threshold| MorselScheduler { threshold });
        interpreter.vms = if self.threshold.is_some() {
            vec![MacroVm::new()]
        } else {
            Vec::new()
        };
        super::budget::adopt(self.deadline);
        super::context_api::install_named_files(&self.named_files);
        interpreter
    }
}

/// The macro interpreter evaluates Haxe AST expressions at compile time.
pub struct MacroInterpreter {
    /// Variable environment with lexical scoping
    env: Environment,
    call_frames: Vec<Environment>,
    /// Macro registry for looking up macro definitions
    registry: MacroRegistry,
    /// Current call depth (for recursion detection)
    call_depth: usize,
    /// Maximum call depth
    max_call_depth: usize,
    /// Accumulated trace output
    trace_output: Vec<String>,
    /// Types `Context.defineType` defined during this interpreter's run.
    pub(crate) defined_types: Vec<super::context_api::DefinedType>,
    /// `onAfterTyping`/`onGenerate` callbacks registered during this run.
    pub(crate) hooks: Vec<(String, MacroValue)>,
    pub(crate) global_metadata: Vec<super::compiler_api::GlobalMetadata>,
    pub(crate) compiler_defines: BTreeMap<String, String>,
    pub(crate) source_file: Option<Arc<str>>,
    /// Import map: short class name → fully qualified name
    /// e.g., "Context" → "haxe.macro.Context"
    import_map: Arc<BTreeMap<String, String>>,
    /// The calling module's own imports, as written: `Context.getLocalImports`.
    pub local_imports: Vec<parser::Import>,
    /// Qualified name of the class the macro call sits in: `Context.getLocalClass`.
    pub local_class: Option<String>,
    /// Class registry for fallback dispatch to any imported/user class
    class_registry: Option<Arc<ClassRegistry>>,
    /// What `resolve_class_name` has answered, by the import map it read.
    resolved_class_names: RefCell<rustc_hash::FxHashMap<usize, ResolvedNames>>,
    /// Methods of the registry in call-time form, by the address of their record.
    prepared_methods: RefCell<rustc_hash::FxHashMap<usize, Arc<PreparedMethod>>>,
    prepared_classes: RefCell<rustc_hash::FxHashMap<String, Arc<PreparedClass>>>,
    /// The names of method bodies by address, for traces.
    body_names: RefCell<rustc_hash::FxHashMap<usize, Arc<str>>>,
    /// The runtime class a resolved name stands for, if any.
    runtime_names: RefCell<rustc_hash::FxHashMap<String, Option<String>>>,
    /// The file id of the source file last named, as a position carries it.
    file_id: RefCell<(String, u32)>,
    /// What `Class.member` reads mean, by the address of the read.
    field_sites: RefCell<rustc_hash::FxHashMap<usize, FieldSiteEntry>>,
    /// Free variables of function literal bodies, by body address.
    closure_vars:
        RefCell<rustc_hash::FxHashMap<usize, (Arc<Expr>, Arc<std::collections::BTreeSet<String>>)>>,
    /// Arrow function bodies copied for sharing, by the address of the original.
    arrow_bodies: RefCell<rustc_hash::FxHashMap<usize, Arc<Expr>>>,
    /// Static variables by class and name; none where the class declares no such variable.
    static_slots: RefCell<
        rustc_hash::FxHashMap<String, rustc_hash::FxHashMap<String, Option<Arc<StaticSlot>>>>,
    >,
    /// Cache of extracted class data for constructor calls (avoids re-cloning)
    class_data_cache: BTreeMap<String, Arc<CachedClassData>>,
    /// Bytecode VMs idle between runs. A call takes one and gives it back, so
    /// a nested call reuses the VM a finished call left rather than building one.
    vms: Vec<MacroVm>,
    /// Sibling static methods that call sites of compiled code reached, by site address.
    sibling_calls: rustc_hash::FxHashMap<usize, SiblingCall>,
    /// Where method calls on instances went, by chunk and instruction.
    object_calls: rustc_hash::FxHashMap<(usize, u32), ObjectCall>,
    /// Whether the import map it names, kept alive here, names a basic type.
    primitive_shadow: Option<(Arc<BTreeMap<String, String>>, bool)>,
    record: Option<Record>,
    /// Compiles function bodies to bytecode; none where the VM is off.
    scheduler: Option<MorselScheduler>,
    /// Function bodies seen by the scheduler, by body address.
    tiered: rustc_hash::FxHashMap<usize, TieredBody>,
    /// Macro context for @:build macros. When set, `Context.getBuildFields()`
    /// and `Context.getLocalClass()` return the class being built. Without
    /// this, those APIs return empty/null.
    pub macro_context: Option<super::context_api::MacroContext>,
    /// Stack of classes whose macros are currently executing.
    /// Bare identifier calls inside a macro body (e.g. `parseValue(...)`
    /// inside `tink.Json.parse`) fall back to this class's static methods
    /// when not found as builtins, env vars, or registered macros.
    /// Stack so nested macro calls restore the outer class on return.
    macro_class_stack: Vec<Arc<str>>,
    /// Getters running, by object and property: inside its own accessor a
    /// property is its storage.
    running_getters: Vec<(Shared<ObjectFields>, String)>,
    /// The receiver an abstract method left in `this`, when it reassigned it;
    /// the call site stores it back into the receiver's place.
    updated_this: Option<MacroValue>,
    /// Bare constructors in result position of a typed `var` initialiser,
    /// by node address, with the enum the declaration names.
    expected_enums: rustc_hash::FxHashMap<usize, String>,
    characters: super::strings::Characters,
    /// How much of a macro's work may run on worker threads.
    parallel: super::parallel::Policy,
    /// Whether this interpreter runs the iterations of a loop for a committer.
    speculating_loop: bool,
    /// The callee of the call statement being evaluated, where its value is
    /// discarded; 0 elsewhere.
    statement_callee: usize,
}

impl MacroInterpreter {
    /// The macro context, if the macro has one. A speculation never has it, so
    /// asking for it ends the speculation.
    fn ctx_mut(&mut self) -> Option<&mut super::context_api::MacroContext> {
        super::parallel::abort();
        self.macro_context.as_mut()
    }

    fn ctx_ref(&self) -> Option<&super::context_api::MacroContext> {
        super::parallel::abort();
        self.macro_context.as_ref()
    }

    fn dependencies(&self) -> Option<&super::dependencies::Dependencies> {
        self.macro_context
            .as_ref()
            .map(|context| &context.dependencies)
            .or_else(|| {
                self.class_registry
                    .as_ref()
                    .map(|classes| &classes.dependencies)
            })
    }

    fn is_untyped_expression_macro(&self) -> bool {
        self.macro_context
            .as_ref()
            .is_none_or(|ctx| ctx.is_expression_macro && !ctx.has_typer())
    }

    /// Whether `RAYZOR_MACRO_VM` leaves the bytecode tier on: it is, unless set to `0`, `off` or `false`.
    fn vm_enabled(setting: Option<&str>) -> bool {
        !matches!(setting, Some("0" | "off" | "false"))
    }

    /// Create a new scheduler+VM pool unless bytecode tiering is turned off.
    fn make_vm_and_scheduler() -> (Vec<MacroVm>, Option<MorselScheduler>) {
        if Self::vm_enabled(std::env::var("RAYZOR_MACRO_VM").ok().as_deref()) {
            let threshold = std::env::var("RAYZOR_MACRO_VM_THRESHOLD")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2u32);
            (vec![MacroVm::new()], Some(MorselScheduler { threshold }))
        } else {
            (Vec::new(), None)
        }
    }

    pub fn new(registry: MacroRegistry) -> Self {
        let (vms, scheduler) = Self::make_vm_and_scheduler();
        Self {
            env: Environment::new(),
            call_frames: Vec::new(),
            registry,
            call_depth: 0,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            trace_output: Vec::new(),
            defined_types: Vec::new(),
            hooks: Vec::new(),
            global_metadata: Vec::new(),
            compiler_defines: BTreeMap::new(),
            source_file: None,
            import_map: Arc::default(),
            class_registry: None,
            resolved_class_names: Default::default(),
            prepared_methods: Default::default(),
            body_names: Default::default(),
            prepared_classes: Default::default(),
            runtime_names: Default::default(),
            static_slots: Default::default(),
            closure_vars: Default::default(),
            arrow_bodies: Default::default(),
            field_sites: Default::default(),
            file_id: Default::default(),
            class_data_cache: BTreeMap::new(),
            local_imports: Vec::new(),
            local_class: None,
            vms,
            sibling_calls: Default::default(),
            object_calls: Default::default(),
            primitive_shadow: None,
            record: None,
            scheduler,
            tiered: Default::default(),
            macro_context: None,
            macro_class_stack: Vec::new(),
            running_getters: Vec::new(),
            expected_enums: Default::default(),
            updated_this: None,
            characters: Default::default(),
            parallel: Default::default(),
            speculating_loop: false,
            statement_callee: 0,
        }
    }

    /// Create an interpreter with import mappings from the source file.
    pub fn with_imports(registry: MacroRegistry, import_map: BTreeMap<String, String>) -> Self {
        let (vms, scheduler) = Self::make_vm_and_scheduler();
        Self {
            env: Environment::new(),
            call_frames: Vec::new(),
            registry,
            call_depth: 0,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            trace_output: Vec::new(),
            defined_types: Vec::new(),
            hooks: Vec::new(),
            global_metadata: Vec::new(),
            compiler_defines: BTreeMap::new(),
            source_file: None,
            import_map: Arc::new(import_map),
            class_registry: None,
            resolved_class_names: Default::default(),
            prepared_methods: Default::default(),
            body_names: Default::default(),
            prepared_classes: Default::default(),
            runtime_names: Default::default(),
            static_slots: Default::default(),
            closure_vars: Default::default(),
            arrow_bodies: Default::default(),
            field_sites: Default::default(),
            file_id: Default::default(),
            class_data_cache: BTreeMap::new(),
            local_imports: Vec::new(),
            local_class: None,
            vms,
            sibling_calls: Default::default(),
            object_calls: Default::default(),
            primitive_shadow: None,
            record: None,
            scheduler,
            tiered: Default::default(),
            macro_context: None,
            macro_class_stack: Vec::new(),
            running_getters: Vec::new(),
            expected_enums: Default::default(),
            updated_this: None,
            characters: Default::default(),
            parallel: Default::default(),
            speculating_loop: false,
            statement_callee: 0,
        }
    }

    /// Create an interpreter with import mappings and a class registry for extended dispatch.
    /// Class compilation is deferred — the morsel scheduler compiles classes on-demand
    /// when the first macro crosses the call-count threshold.
    pub fn with_class_registry(
        registry: MacroRegistry,
        import_map: BTreeMap<String, String>,
        class_registry: Arc<ClassRegistry>,
    ) -> Self {
        let (vms, scheduler) = Self::make_vm_and_scheduler();
        Self {
            env: Environment::new(),
            call_frames: Vec::new(),
            registry,
            call_depth: 0,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            trace_output: Vec::new(),
            defined_types: Vec::new(),
            hooks: Vec::new(),
            global_metadata: Vec::new(),
            compiler_defines: BTreeMap::new(),
            source_file: None,
            import_map: Arc::new(import_map),
            class_registry: Some(class_registry),
            resolved_class_names: Default::default(),
            prepared_methods: Default::default(),
            body_names: Default::default(),
            prepared_classes: Default::default(),
            runtime_names: Default::default(),
            static_slots: Default::default(),
            closure_vars: Default::default(),
            arrow_bodies: Default::default(),
            field_sites: Default::default(),
            file_id: Default::default(),
            class_data_cache: BTreeMap::new(),
            local_imports: Vec::new(),
            local_class: None,
            vms,
            sibling_calls: Default::default(),
            object_calls: Default::default(),
            primitive_shadow: None,
            record: None,
            scheduler,
            tiered: Default::default(),
            macro_context: None,
            macro_class_stack: Vec::new(),
            running_getters: Vec::new(),
            expected_enums: Default::default(),
            updated_this: None,
            characters: Default::default(),
            parallel: Default::default(),
            speculating_loop: false,
            statement_callee: 0,
        }
    }

    /// Push the name of the class whose macro is about to execute.
    /// See `macro_class_stack` on the struct for why this exists.
    pub fn push_macro_class(&mut self, class_name: String) {
        self.macro_class_stack.push(class_name.into());
    }

    /// Pop the most recently pushed macro class context.
    pub fn pop_macro_class(&mut self) -> Option<String> {
        self.macro_class_stack.pop().map(|name| name.to_string())
    }

    /// Get a reference to the environment
    pub fn env(&self) -> &Environment {
        &self.env
    }

    /// Get a mutable reference to the environment
    pub fn env_mut(&mut self) -> &mut Environment {
        &mut self.env
    }

    /// Get the macro registry
    pub fn registry(&self) -> &MacroRegistry {
        &self.registry
    }

    /// Get a mutable reference to the macro registry
    pub fn registry_mut(&mut self) -> &mut MacroRegistry {
        &mut self.registry
    }

    /// Get accumulated trace output
    pub fn trace_output(&self) -> &[String] {
        &self.trace_output
    }

    /// Take accumulated trace output, draining the internal buffer
    pub fn take_trace_output(&mut self) -> Vec<String> {
        std::mem::take(&mut self.trace_output)
    }

    /// Define a variable in the current environment scope
    pub fn define_variable(&mut self, name: &str, value: MacroValue) {
        self.env.define(name, value);
    }

    /// Evaluate an expression, returning a MacroValue
    /// A macro Type value as the text `Std.string` gives it; others unchanged.
    fn type_as_text(&mut self, value: MacroValue) -> MacroValue {
        match &value {
            MacroValue::Type(id) => self
                .ctx_mut()
                .and_then(|ctx| ctx.format_type(*id, true))
                .map(|s| MacroValue::String(Arc::from(s.as_str())))
                .unwrap_or(value),
            _ => value,
        }
    }

    /// `left op right` on evaluated operands: abstract operators first, then
    /// the shared arithmetic.
    pub(crate) fn binary_values(
        &mut self,
        op: &BinaryOp,
        left: MacroValue,
        right: MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if let Some(value) = self.abstract_binary(op, &left, &right, location)? {
            return Ok(value);
        }
        let (left, right) = if *op == BinaryOp::Add {
            (self.type_as_text(left), self.type_as_text(right))
        } else {
            (left, right)
        };
        ast_bridge::apply_binary_op(op, &left, &right, location)
    }

    /// `base.field` once `base` is a value: a class static, a getter, or a plain field.
    pub(crate) fn field_of_value(
        &mut self,
        base_val: MacroValue,
        field: &str,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.read_field(&base_val, field, None, location)
    }

    /// `field_of_value` for a compiled read site, which finds the field of an
    /// object through its cache.
    pub(crate) fn field_of_cached(
        &mut self,
        base_val: &MacroValue,
        field: &str,
        cache: &FieldCache,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.read_field(base_val, field, Some(cache), location)
    }

    fn read_field(
        &mut self,
        base_val: &MacroValue,
        field: &str,
        cache: Option<&FieldCache>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if let MacroValue::Class(name) = base_val
            && let Some(value) = self.read_class_static(Some(name), field)?
        {
            return Ok(value);
        }
        if let MacroValue::Class(name) = base_val
            && field == "new"
            && let Some(constructor) = self.constructor_function(name)
        {
            return Ok(constructor);
        }
        if let MacroValue::Object(object) = base_val {
            // One lock gives the class the object is an instance of and the field.
            let (owner, value) = object.with(|fields| {
                let value = if field == "length" {
                    None
                } else {
                    match cache {
                        Some(cache) => fields.get_cached(field, cache),
                        None => fields.get(field),
                    }
                    .cloned()
                };
                (fields.class_of().cloned(), value)
            });
            // A property with a `get` accessor reads through it.
            if let Some(owner) = owner.as_ref().and_then(MacroValue::as_string)
                && self
                    .class_registry
                    .as_ref()
                    .is_some_and(|registry| registry.reads_through_getter(owner, field))
                && !self
                    .running_getters
                    .iter()
                    .any(|(running, name)| running.ptr_eq(object) && name == field)
            {
                self.running_getters
                    .push((object.clone(), field.to_string()));
                let value =
                    self.object_method(object, &format!("get_{field}"), Vec::new(), location);
                self.running_getters.pop();
                return value;
            }
            if let Some(value) = value {
                return Ok(value);
            }
        }
        self.field_access(base_val, field, location)
    }

    /// `Class.new` as a function: it takes the constructor's parameters and
    /// constructs the class.
    fn constructor_function(&self, class: &str) -> Option<MacroValue> {
        let registry = self.class_registry.as_ref()?;
        let info = registry.find_executable_class(class)?;
        let params = info
            .constructor
            .as_ref()
            .map(|constructor| constructor.params.as_slice())
            .unwrap_or_default();
        let span = Span::default();
        let at = |kind| Expr { kind, span };
        let mut parts: Vec<String> = info.qualified_name.split('.').map(str::to_string).collect();
        let name = parts.pop()?;
        let body = at(ExprKind::New {
            type_path: parser::TypePath {
                package: parts,
                name,
                sub: None,
            },
            params: Vec::new(),
            args: params
                .iter()
                .map(|param| at(ExprKind::Ident(param.name.clone())))
                .collect(),
        });
        Some(MacroValue::Function(Arc::new(MacroFunction {
            name: format!("{}.new", info.qualified_name),
            params: params.iter().map(MacroParam::from_function_param).collect(),
            body: Arc::new(body),
            captures: Default::default(),
            context: Some(self.function_context()),
            return_type: None,
            static_target: None,
            owner: super::parallel::owner(),
        })))
    }

    /// Where `span` is, in the file being run.
    pub(crate) fn location_of(&self, span: parser::Span) -> SourceLocation {
        match self.source_file.as_deref() {
            Some(file) if span.start < super::errors::NAMED_FILE_SPAN => {
                let mut known = self.file_id.borrow_mut();
                if known.0 != file {
                    known.0 = file.to_string();
                    known.1 = super::context_api::named_file_id(file);
                }
                SourceLocation::new(known.1, 0, span.end as u32, span.start as u32)
            }
            Some(file) => super::context_api::source_position(file, span),
            None => span_to_location(span),
        }
    }

    pub fn eval_expr(&mut self, expr: &Expr) -> Result<MacroValue, MacroError> {
        crate::cooperative::checkpoint();
        let location = self.location_of(expr.span);

        match &expr.kind {
            // --- Literals ---
            ExprKind::Int(i) => Ok(MacroValue::Int(*i)),
            ExprKind::Float(f) => Ok(MacroValue::Float(*f)),
            ExprKind::String(s) => Ok(MacroValue::String(Arc::from(s.as_str()))),
            ExprKind::Regex { pattern, flags } => self.new_regexp(pattern, flags, location),
            ExprKind::Bool(b) => Ok(MacroValue::Bool(*b)),
            ExprKind::Null => Ok(MacroValue::Null),
            ExprKind::This => self.env.get("this").ok_or(MacroError::UndefinedVariable {
                name: "this".to_string(),
                location,
            }),

            // --- Identifiers ---
            ExprKind::Ident(name) => {
                if let Some(v) = self.env.get(name) {
                    return Ok(v);
                }
                if let Some((owner, 0)) = self.expected_constructor(expr, name) {
                    return Ok(MacroValue::Enum(
                        Arc::from(owner),
                        Arc::from(name.as_str()),
                        Arc::new(Vec::new()),
                    ));
                }
                // A bare instance field or method inside a method or constructor.
                if let Some(MacroValue::Object(this)) = self.env.get("this") {
                    if name != "__type__" {
                        if let Some(v) = this.read().get(name.as_str()) {
                            return Ok(v.clone());
                        }
                        if let Some(method) = self.bound_method(&this, name) {
                            return Ok(method);
                        }
                    }
                }
                if let Some(v) = self.read_class_static(None, name)? {
                    return Ok(v);
                }
                if let Some((owner, member)) = self.static_field_import(name)
                    && let Some(value) = self.read_class_static(Some(&owner), &member)?
                {
                    return Ok(value);
                }
                let imported = self
                    .import_map
                    .get(WILDCARD_OWNERS_KEY)
                    .map(|owners| owners.split('\n').map(str::to_string).collect::<Vec<_>>())
                    .unwrap_or_default();
                for owner in imported {
                    if let Some(value) = self.read_class_static(Some(&owner), name)? {
                        return Ok(value);
                    }
                }
                if let Some(owner) = self.visible_enum_constant(name)
                    && let Some(value) = self.read_class_static(Some(&owner), name)?
                {
                    return Ok(value);
                }
                // A static helper used as a callback retains its declaring class.
                if let Some(class) = self.macro_class_stack.last()
                    && let Some(registry) = &self.class_registry
                    && let Some(method) = registry.find_static_method(class, name)
                {
                    return Ok(MacroValue::Function(Arc::new(MacroFunction {
                        name: format!("{class}.{name}"),
                        params: method
                            .params
                            .iter()
                            .map(MacroParam::from_function_param)
                            .collect(),
                        body: method.body.clone(),
                        captures: Default::default(),
                        context: None,
                        return_type: method.return_type.clone(),
                        static_target: None,
                        owner: super::parallel::owner(),
                    })));
                }
                // A bare method of the running instance, as a value bound to it.
                if let Some((_, arity)) = self.this_with_method(name) {
                    let span = expr.span;
                    let at = |kind| Expr { kind, span };
                    let params: Vec<String> = (0..arity).map(|i| format!("__a{i}")).collect();
                    let body = at(ExprKind::Call {
                        expr: Box::new(at(ExprKind::Field {
                            expr: Box::new(at(ExprKind::This)),
                            field: name.clone(),
                            is_optional: false,
                        })),
                        args: params
                            .iter()
                            .map(|p| at(ExprKind::Ident(p.clone())))
                            .collect(),
                    });
                    let this = std::collections::BTreeSet::from(["this".to_string()]);
                    return Ok(MacroValue::Function(Arc::new(MacroFunction {
                        name: name.clone(),
                        params: params
                            .into_iter()
                            .map(|name| MacroParam {
                                name,
                                optional: true,
                                rest: false,
                                default_value: None,
                                type_hint: None,
                                primitive: None,
                            })
                            .collect(),
                        body: Arc::new(body),
                        captures: self.env.capture_used(&this),
                        context: Some(self.function_context()),
                        return_type: None,
                        static_target: None,
                        owner: super::parallel::owner(),
                    })));
                }
                // Bare enum-constructor identifiers from haxe.macro.Expr —
                // `APublic`, `AInline`, etc. — appear unbound in build macros
                // because the interpreter doesn't load enum declarations.
                // Map them to plain strings so `value_to_class_field` (which
                // matches on `"Public" | "Static" | ...`) accepts either
                // constructor form.
                if !self.expects_macro_enum(expr)
                    && let Some((owner, 0)) = self.user_enum_constructor(name)
                {
                    return Ok(MacroValue::Enum(
                        Arc::from(owner),
                        Arc::from(name.as_str()),
                        Arc::new(Vec::new()),
                    ));
                }
                if let Some(stripped) = enum_ident_as_string(name) {
                    return Ok(MacroValue::String(Arc::from(stripped)));
                }
                // A no-argument constructor of a haxe.macro enum, as a value.
                if let Some(enum_name) = expr_enum_value(name) {
                    return Ok(MacroValue::Enum(
                        Arc::from(enum_name),
                        Arc::from(name.as_str()),
                        Arc::new(Vec::new()),
                    ));
                }
                if let Some((owner, 0)) = self.scoped_enum_constructor(name) {
                    return Ok(MacroValue::Enum(
                        Arc::from(owner),
                        Arc::from(name.as_str()),
                        Arc::new(Vec::new()),
                    ));
                }
                // The one enum abstract declaring `name`, as an expected type
                // would select it (`node.nodeType != Element`), once nothing in
                // scope defines the name.
                if let Some(owner) = self
                    .class_registry
                    .as_ref()
                    .and_then(|registry| registry.enum_constant_owner(name))
                    && let Some(value) = self.read_class_static(Some(&owner), name)?
                {
                    return Ok(value);
                }
                if let Some(name) = self.runtime_class_name(name) {
                    return Ok(MacroValue::Class(Arc::from(name)));
                }
                Err(MacroError::UndefinedVariable {
                    name: name.clone(),
                    location,
                })
            }

            // --- Variable declarations ---
            ExprKind::Var {
                name,
                expr: init,
                type_hint,
                ..
            } => {
                let value = if let Some(init_expr) = init {
                    self.eval_typed_init(init_expr, type_hint.as_ref())?
                } else {
                    MacroValue::Null
                };
                let value = self.coerce_value(value, type_hint.as_ref(), location)?;
                self.env.define(name, value.clone());
                Ok(value)
            }

            ExprKind::Final {
                name,
                expr: init,
                type_hint,
                ..
            } => {
                let value = if let Some(init_expr) = init {
                    self.eval_typed_init(init_expr, type_hint.as_ref())?
                } else {
                    MacroValue::Null
                };
                let value = self.coerce_value(value, type_hint.as_ref(), location)?;
                self.env.define(name, value.clone());
                Ok(value)
            }

            // --- Assignment ---
            ExprKind::Assign { left, op, right } => self.eval_assignment(left, op, right),

            // --- Binary operations ---
            ExprKind::Binary { left, op, right } => {
                let left_val = self.eval_value(left)?;
                if matches!(left_val, MacroValue::Bool(_) | MacroValue::Null) {
                    if *op == BinaryOp::And && !left_val.is_truthy() {
                        return Ok(MacroValue::Bool(false));
                    }
                    if *op == BinaryOp::Or && left_val.is_truthy() {
                        return Ok(MacroValue::Bool(true));
                    }
                }
                let hinted = matches!(op, BinaryOp::Eq | BinaryOp::NotEq)
                    .then(|| self.hinted_constructor(&left_val, right))
                    .flatten();
                let right_val = match hinted {
                    Some(value) => value,
                    None => self.eval_value(right)?,
                };
                self.binary_values(op, left_val, right_val, location)
            }

            // --- Unary operations ---
            ExprKind::Unary { op, expr: inner } => match op {
                // Pre/post inc/dec need lvalue access: compute the new value,
                // then write it back through the same target machinery
                // `eval_assignment` uses. Evaluating `inner` once and handing
                // it to `apply_unary_op` silently drops the store, so `x++`
                // becomes a no-op and loops like `while (i<n) i++` never
                // terminate.
                UnaryOp::PreIncr | UnaryOp::PostIncr | UnaryOp::PreDecr | UnaryOp::PostDecr => {
                    self.eval_inc_dec(op, inner, location)
                }
                _ => {
                    let val = self.eval_expr(inner)?;
                    self.apply_unary_op(op, &val, location)
                }
            },

            // --- Ternary ---
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let cond_val = self.eval_expr(cond)?;
                if cond_val.is_truthy() {
                    self.eval_expr(then_expr)
                } else {
                    self.eval_expr(else_expr)
                }
            }

            // --- Parenthesized expression ---
            ExprKind::Paren(inner) => self.eval_expr(inner),
            ExprKind::Tuple(_) => Err(MacroError::RuntimeError {
                message: "Tuple literals not supported in macro context".to_string(),
                location: SourceLocation::unknown(),
            }),

            // --- Block ---
            ExprKind::Block(elements) => self.eval_block(elements),

            // --- If/else ---
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond_val = self.eval_expr(cond)?;
                if cond_val.is_truthy() {
                    self.eval_expr(then_branch)
                } else if let Some(else_br) = else_branch {
                    self.eval_expr(else_br)
                } else {
                    Ok(MacroValue::Null)
                }
            }

            // --- While loop ---
            ExprKind::While { cond, body } => {
                loop {
                    self.check_budget(expr)?;
                    let cond_val = self.eval_expr(cond)?;
                    if !cond_val.is_truthy() {
                        break;
                    }
                    match self.eval_expr(body) {
                        Err(MacroError::Break) => break,
                        Err(MacroError::Continue) => continue,
                        Err(e) => return Err(e),
                        Ok(_) => {}
                    }
                }
                Ok(MacroValue::Null)
            }

            // --- Do-while loop ---
            ExprKind::DoWhile { body, cond } => {
                loop {
                    self.check_budget(expr)?;
                    match self.eval_expr(body) {
                        Err(MacroError::Break) => break,
                        Err(MacroError::Continue) => {}
                        Err(e) => return Err(e),
                        Ok(_) => {}
                    }
                    let cond_val = self.eval_expr(cond)?;
                    if !cond_val.is_truthy() {
                        break;
                    }
                }
                Ok(MacroValue::Null)
            }

            // --- For loop (Haxe: for (x in iter)) ---
            ExprKind::ArrayComprehension {
                for_parts,
                expr: body,
            } => {
                let mut out = Vec::new();
                self.eval_comprehension(for_parts, &mut |slf| {
                    slf.eval_array_comprehension_body(body, &mut out)
                })?;
                Ok(MacroValue::array(out))
            }
            ExprKind::MapComprehension {
                for_parts,
                key,
                value,
            } => {
                let mut out = super::map_entries::MapEntries::new();
                self.eval_comprehension(for_parts, &mut |slf| {
                    let mut key = key.as_ref();
                    while let ExprKind::If {
                        cond,
                        then_branch,
                        else_branch: None,
                    } = &key.kind
                    {
                        if !slf.eval_expr(cond)?.is_truthy() {
                            return Ok(());
                        }
                        key = then_branch;
                    }
                    let k = slf.eval_expr(key)?;
                    let v = slf.eval_expr(value)?;
                    MacroValue::insert_map_entry(&mut out, k, v);
                    Ok(())
                })?;
                Ok(MacroValue::map(out))
            }
            ExprKind::For {
                var,
                key_var,
                iter,
                body,
            } => {
                let iter_val = self.eval_expr(iter)?;
                if key_var.is_none() {
                    self.env.push_scope();
                    // The iterations of a loop over an array may run on worker
                    // threads; a loop that stops being worth it, or whose
                    // array changes, is left to the loop below.
                    let mut shared = false;
                    let mut resumed = None;
                    if self.parallel.threads > 1
                        && !self.speculating_loop
                        && !super::parallel::in_speculation()
                        && !(self.has_method(&iter_val, "hasNext")
                            && self.has_method(&iter_val, "next"))
                        && !self.has_method(&iter_val, "iterator")
                        && let MacroValue::Array(array) = iter_val.underlying()
                    {
                        shared = true;
                        resumed = match self.parallel_array_loop(array, var, body, location) {
                            Ok(at) => at.map(|at| (array.clone(), at)),
                            Err(error) => {
                                self.env.pop_scope();
                                return match error {
                                    MacroError::Break => Ok(MacroValue::Null),
                                    error => Err(error),
                                };
                            }
                        };
                    }
                    let result = match resumed {
                        Some((array, at)) => self.run_array_loop(&array, at, var, body, location),
                        None if shared => Ok(()),
                        None => self.visit_iterable(iter_val, location, &mut |this, item| {
                            this.env.define(var, item);
                            match this.eval_stmt(body) {
                                Ok(_) | Err(MacroError::Continue) => Ok(()),
                                Err(error) => Err(error),
                            }
                        }),
                    };
                    self.env.pop_scope();
                    return match result {
                        Ok(()) | Err(MacroError::Break) => Ok(MacroValue::Null),
                        Err(error) => Err(error),
                    };
                }
                let items = if key_var.is_some() {
                    match &iter_val {
                        MacroValue::Map(entries) => entries.read().to_vec(),
                        _ => self
                            .get_iterable(&iter_val, location)?
                            .into_iter()
                            .enumerate()
                            .map(|(index, value)| (MacroValue::Int(index as i64), value))
                            .collect(),
                    }
                } else {
                    self.get_iterable(&iter_val, location)?
                        .into_iter()
                        .map(|value| (MacroValue::Null, value))
                        .collect()
                };

                self.env.push_scope();
                for (key, item) in items {
                    if let Err(e) = self.check_budget(expr) {
                        self.env.pop_scope();
                        return Err(e);
                    }
                    if let Some(key_var) = key_var {
                        self.env.define(key_var, key);
                    }
                    self.env.define(var, item);
                    match self.eval_expr(body) {
                        Err(MacroError::Break) => break,
                        Err(MacroError::Continue) => continue,
                        Err(e) => {
                            self.env.pop_scope();
                            return Err(e);
                        }
                        Ok(_) => {}
                    }
                }
                self.env.pop_scope();
                Ok(MacroValue::Null)
            }

            // --- Switch ---
            ExprKind::Switch {
                expr: switch_expr,
                cases,
                default,
            } => {
                let val = self.eval_expr(switch_expr)?;
                for case in cases {
                    for pattern in &case.patterns {
                        // A case's bindings are its own, matched or not.
                        self.env.push_scope();
                        let matched = match self.match_pattern(&val, pattern) {
                            Ok(true) => match &case.guard {
                                Some(guard) => self.eval_expr(guard).map(|v| v.is_truthy()),
                                None => Ok(true),
                            },
                            other => other,
                        };
                        let result = match matched {
                            Ok(true) => Some(self.eval_expr(&case.body)),
                            Ok(false) => None,
                            Err(error) => Some(Err(error)),
                        };
                        self.env.pop_scope();
                        if let Some(result) = result {
                            return result;
                        }
                    }
                }
                if let Some(def) = default {
                    self.eval_expr(def)
                } else {
                    Ok(MacroValue::Null)
                }
            }

            // --- Return ---
            ExprKind::Return(value) => {
                let ret_val = if let Some(expr) = value {
                    self.eval_expr(expr)?
                } else {
                    MacroValue::Null
                };
                Err(MacroError::Return {
                    value: Some(Box::new(ret_val)),
                })
            }

            // --- Break / Continue ---
            ExprKind::Break => Err(MacroError::Break),
            ExprKind::Continue => Err(MacroError::Continue),

            // --- Throw ---
            ExprKind::Throw(inner) => {
                let val = self.eval_expr(inner)?;
                Err(MacroError::Thrown {
                    value: Box::new(val),
                    location,
                })
            }

            // --- Try/catch ---
            ExprKind::Try {
                expr: try_expr,
                catches,
                finally_block,
            } => {
                let result = self.eval_expr(try_expr);
                match result {
                    Ok(val) => {
                        if let Some(finally) = finally_block {
                            self.eval_expr(finally)?;
                        }
                        Ok(val)
                    }
                    // Host suspension is not a Haxe exception. Retry with a
                    // live typer before the macro chooses a recovery branch.
                    Err(e)
                        if !e.is_control_flow()
                            && !matches!(
                                e,
                                MacroError::TimeBudgetExceeded { .. }
                                    | MacroError::NeedsTyper { .. }
                                    | MacroError::NeedsModule { .. }
                                    | MacroError::PreviewPending { .. }
                            ) =>
                    {
                        let err_val = Self::caught_value(&e);
                        if let Some(catch) = catches.iter().find(|c| self.catch_admits(c, &e)) {
                            self.env.push_scope();
                            self.env.define(&catch.var, err_val);
                            let catch_result = self.eval_expr(&catch.body);
                            self.env.pop_scope();

                            if let Some(finally) = finally_block {
                                self.eval_expr(finally)?;
                            }
                            catch_result
                        } else {
                            if let Some(finally) = finally_block {
                                self.eval_expr(finally)?;
                            }
                            Err(e)
                        }
                    }
                    Err(e) => {
                        // Control flow errors propagate through try/catch
                        if let Some(finally) = finally_block {
                            let _ = self.eval_expr(finally);
                        }
                        Err(e)
                    }
                }
            }

            // --- Function call ---
            ExprKind::Call { expr: callee, args } => self.eval_call(callee, args, location),

            // --- Field access ---
            // `Reflect.compare` as a value: a function forwarding to the call.
            ExprKind::Field {
                expr: base, field, ..
            } if matches!(&base.kind, ExprKind::Ident(c)
                if matches!(c.as_str(), "Reflect" | "Std" | "Type" | "StringTools" | "Math" | "Lambda")
                    && self.env.get(c).is_none()) =>
            {
                if let ExprKind::Ident(class) = &base.kind
                    && let Some(value) = self.read_class_static(Some(class), field)?
                {
                    return Ok(value);
                }
                let ExprKind::Ident(class) = &base.kind else {
                    unreachable!()
                };
                let owner = self.resolve_class_name(class);
                let signature = self
                    .class_registry
                    .as_ref()
                    .and_then(|registry| registry.method_signature(&owner, field));
                Ok(MacroValue::Function(Arc::new(MacroFunction {
                    name: format!("{owner}.{field}"),
                    params: signature
                        .map(|signature| {
                            signature
                                .function
                                .params
                                .iter()
                                .map(MacroParam::from_function_param)
                                .collect()
                        })
                        .unwrap_or_default(),
                    body: Arc::new(Expr {
                        kind: ExprKind::Null,
                        span: expr.span,
                    }),
                    captures: BTreeMap::new(),
                    context: None,
                    return_type: signature
                        .and_then(|signature| signature.function.return_type.clone()),
                    static_target: Some((owner, field.clone())),
                    owner: super::parallel::owner(),
                })))
            }
            // `Binop.OpAdd`, `ExprDef.EBreak`: a qualified no-argument constructor.
            ExprKind::Field {
                expr: base, field, ..
            } if path_ends_with_expr_enum(base)
                && !matches!(&base.kind, ExprKind::Ident(b) if self.env.get(b).is_some())
                && !self.names_user_enum(base) =>
            {
                match expr_enum_value(field) {
                    Some(enum_name) => Ok(MacroValue::Enum(
                        Arc::from(enum_name),
                        Arc::from(field.as_str()),
                        Arc::new(Vec::new()),
                    )),
                    None if enum_ident_as_string(field).is_some() => Ok(MacroValue::String(
                        Arc::from(enum_ident_as_string(field).unwrap_or_default()),
                    )),
                    None => {
                        let base_val = self.eval_expr(base)?;
                        self.field_access(&base_val, field, location)
                    }
                }
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                // `'x'.code`
                if field == "code"
                    && let ExprKind::String(text) = &base.kind
                    && let Some(character) = text.chars().next()
                {
                    return Ok(MacroValue::Int(character as i64));
                }
                let mut local = None;
                match &base.kind {
                    ExprKind::Ident(class) => match self.env.get(class) {
                        Some(value) => local = Some(value),
                        None => match &*self.field_site(expr, class, field) {
                            FieldSite::Class(name) => {
                                return Ok(MacroValue::Class(Arc::from(name.as_str())));
                            }
                            FieldSite::Static(slot) => {
                                if let Some(value) = self.read_slot(slot)? {
                                    return Ok(value);
                                }
                            }
                            FieldSite::Constant(owner) => {
                                return Ok(MacroValue::Enum(
                                    Arc::from(owner.as_str()),
                                    Arc::from(field.as_str()),
                                    Arc::new(Vec::new()),
                                ));
                            }
                            FieldSite::Value => {}
                            FieldSite::Unmemoized => {
                                if let Some(value) = self.qualified_member(expr, base, field)? {
                                    return Ok(value);
                                }
                            }
                        },
                    },
                    _ => {
                        if let Some(value) = self.qualified_member(expr, base, field)? {
                            return Ok(value);
                        }
                    }
                }
                let base_val = match local {
                    Some(value) => value,
                    None => self.eval_expr(base)?,
                };
                self.field_of_value(base_val, field, location)
            }

            // --- Array indexing ---
            ExprKind::Index { expr: base, index } => {
                let base_val = self.eval_expr(base)?;
                let idx_val = self.eval_expr(index)?;
                self.index_access(&base_val, &idx_val, location)
            }

            // --- Array literal ---
            ExprKind::Array(elements) => {
                let mut values = Vec::with_capacity(elements.len());
                for elem in elements {
                    values.push(self.eval_value(elem)?);
                }
                Ok(MacroValue::array(values))
            }

            // --- Object literal ---
            ExprKind::Object(fields) => {
                let mut map = ObjectFields::new();
                for field in fields {
                    let val = self.eval_value(&field.expr)?;
                    map.set(&field.name, val);
                }
                Ok(MacroValue::object(map))
            }

            // --- Map literal ---
            ExprKind::Map(entries) => {
                let mut map = super::map_entries::MapEntries::new();
                for (key, value) in entries {
                    let k = self.eval_expr(key)?;
                    let v = self.eval_expr(value)?;
                    MacroValue::insert_map_entry(&mut map, k, v);
                }
                Ok(MacroValue::map(map))
            }

            // --- Function literal ---
            ExprKind::Function(func) => {
                let params: Vec<MacroParam> = func
                    .params
                    .iter()
                    .map(|p| MacroParam::from_function_param(p))
                    .collect();

                let body: Arc<Expr> = func.body.as_ref().map(Arc::clone).unwrap_or_else(|| {
                    Arc::new(Expr {
                        kind: ExprKind::Null,
                        span: Span::default(),
                    })
                });

                let free_vars = self.closure_free_vars(&body, &params);
                let receiver = self.captures_implicit_receiver(&free_vars);
                let value = MacroValue::Function(Arc::new(MacroFunction {
                    name: func.name.clone(),
                    params,
                    body,
                    captures: self.env.capture_used_with(&free_vars, receiver),
                    context: Some(self.function_context()),
                    return_type: func.return_type.clone(),
                    static_target: None,
                    owner: super::parallel::owner(),
                }));
                // `function f() {...}` in a body declares `f`; calls resolve
                // through the live scopes, so the function reaches itself.
                if !func.name.is_empty() {
                    self.env.define(&func.name, value.clone());
                }
                Ok(value)
            }

            // --- Arrow function ---
            ExprKind::Arrow { params, expr: body } => {
                let macro_params: Vec<MacroParam> = params
                    .iter()
                    .map(|p| MacroParam {
                        name: p.name.clone(),
                        optional: false,
                        rest: false,
                        default_value: None,
                        primitive: p.type_hint.as_ref().and_then(Primitive::of),
                        type_hint: p.type_hint.clone(),
                    })
                    .collect();

                let arrow_body = self.arrow_body(body);
                let free_vars = self.closure_free_vars(&arrow_body, &macro_params);
                let receiver = self.captures_implicit_receiver(&free_vars);
                Ok(MacroValue::Function(Arc::new(MacroFunction {
                    name: String::new(),
                    params: macro_params,
                    body: arrow_body,
                    captures: self.env.capture_used_with(&free_vars, receiver),
                    context: Some(self.function_context()),
                    return_type: None,
                    static_target: None,
                    owner: super::parallel::owner(),
                })))
            }

            // --- New object construction ---
            ExprKind::New {
                type_path, args, ..
            } => {
                let name = if type_path.package.is_empty() {
                    type_path.name.clone()
                } else {
                    format!("{}.{}", type_path.package.join("."), type_path.name)
                };

                let mut arg_vals = Vec::with_capacity(args.len());
                for arg in args {
                    arg_vals.push(self.eval_value(arg)?);
                }

                // Resolve through imports (e.g., "Process" → "sys.io.Process")
                let mut resolved_name = self.resolve_class_name(&name);
                for _ in 0..64 {
                    let alias = self
                        .class_registry
                        .as_ref()
                        .and_then(|registry| registry.find_alias(&resolved_name));
                    let Some((parser::Type::Path { path, .. }, imports)) = alias else {
                        break;
                    };
                    let next = if path.package.is_empty() {
                        imports
                            .get(&path.name)
                            .cloned()
                            .unwrap_or_else(|| path.name.clone())
                    } else {
                        path.package
                            .iter()
                            .chain(std::iter::once(&path.name))
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(".")
                    };
                    if next == resolved_name {
                        break;
                    }
                    resolved_name = next;
                }
                self.construct_named(&name, resolved_name, arg_vals, location)
            }

            // --- String interpolation ---
            ExprKind::StringInterpolation(parts) => {
                let mut result = String::new();
                for part in parts {
                    match part {
                        parser::StringPart::Literal(s) => result.push_str(s),
                        parser::StringPart::Interpolation(expr) => {
                            let val = self.eval_expr(expr)?;
                            result.push_str(&val.to_display_string());
                        }
                    }
                }
                Ok(MacroValue::String(Arc::from(result.as_str())))
            }

            // --- Cast ---
            ExprKind::Cast { expr: inner, .. } => {
                // In macro context, casts are no-ops
                self.eval_expr(inner)
            }

            // --- Type check ---
            ExprKind::TypeCheck {
                expr: inner,
                type_hint,
            } => {
                let value = self.eval_expr(inner)?;
                self.coerce_value(value, Some(type_hint), location)
            }

            // --- Macro expression ---
            ExprKind::MacroType(ty) => ReificationEngine::reify_type(ty, &self.env)
                .map_err(|error| error.located_at(location)),
            ExprKind::Macro(inner) if matches!(inner.kind, ExprKind::TypeDecl(_)) => {
                let ExprKind::TypeDecl(decl) = &inner.kind else {
                    unreachable!()
                };
                self.type_definition_value(decl)
                    .map_err(|error| error.located_at(location))
            }
            ExprKind::Macro(inner) => {
                // macro expr — reify the expression, resolving dollar-idents from the environment
                // e.g., `macro trace($e{msg})` resolves $e{msg} using the current env
                self.reify_expression((**inner).clone())
                    .map_err(|error| error.located_at(location))
            }

            // --- Reification block ---
            ExprKind::Reify(inner) => {
                // macro { ... } — reify the expression
                self.reify_expression((**inner).clone())
            }

            // --- Dollar identifier ---
            ExprKind::DollarIdent { name, arg } => {
                if let Some(arg_expr) = arg {
                    // $kind{expr} — evaluate the arg and splice
                    let val = self.eval_expr(arg_expr)?;
                    let result_expr = ReificationEngine::splice_value(name, val, expr.span)?;
                    Ok(MacroValue::expr(result_expr))
                } else {
                    // $name — lookup in environment
                    self.env.get(name).ok_or(MacroError::UndefinedVariable {
                        name: format!("${}", name),
                        location,
                    })
                }
            }

            // --- Metadata expression ---
            ExprKind::Meta { expr: inner, .. } => {
                // Metadata annotations are ignored during interpretation
                self.eval_expr(inner)
            }

            // --- Untyped ---
            ExprKind::Untyped(inner) => self.eval_expr(inner),

            // --- Inline ---
            ExprKind::Inline(inner) => self.eval_expr(inner),

            // Unsupported expressions
            _ => Err(MacroError::UnsupportedOperation {
                operation: format!("expression kind: {:?}", std::mem::discriminant(&expr.kind)),
                location,
            }),
        }
    }

    /// Evaluate a block of elements, returning the last value
    /// An expression whose value is used: there, `{}` is an empty object, not an empty block.
    fn eval_value(&mut self, expr: &Expr) -> Result<MacroValue, MacroError> {
        match &expr.kind {
            ExprKind::Block(elements) if elements.is_empty() => {
                Ok(MacroValue::object(ObjectFields::new()))
            }
            _ => self.eval_expr(expr),
        }
    }

    fn eval_block(&mut self, elements: &[parser::BlockElement]) -> Result<MacroValue, MacroError> {
        self.eval_block_with(elements, false)
    }

    /// A block; `discard` says that its value is not used, so its last
    /// statement is a statement like the rest.
    pub(super) fn eval_block_with(
        &mut self,
        elements: &[parser::BlockElement],
        discard: bool,
    ) -> Result<MacroValue, MacroError> {
        self.env.push_scope();
        let mut result: Result<MacroValue, MacroError> = Ok(MacroValue::Null);
        let last = elements.len().saturating_sub(1);
        for (position, elem) in elements.iter().enumerate() {
            match elem {
                parser::BlockElement::Expr(expr) => match if discard || position < last {
                    self.eval_stmt(expr)
                } else {
                    self.eval_expr(expr)
                } {
                    Ok(val) => result = Ok(val),
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                },
                _ => {
                    // Imports/using/conditionals in blocks — skip for macro context
                }
            }
        }
        // CRITICAL: pop the scope on EVERY exit path, not just success.
        // The earlier `let last = self.eval_expr(expr)?;` form short-circuited
        // out before reaching `pop_scope()`, leaking one block scope per
        // early-return / break / continue / throw. Over a few recursive
        // calls the scope stack grew unboundedly, and identifier lookups
        // found stale outer-scope `pos` values instead of the current
        // function's, which caused mutual-recursion macros (parseValue ↔
        // parseArray ↔ parseNumber in tink.Json) to spin forever.
        self.env.pop_scope();
        result
    }

    /// Evaluate an assignment expression
    fn eval_assignment(
        &mut self,
        left: &Expr,
        op: &AssignOp,
        right: &Expr,
    ) -> Result<MacroValue, MacroError> {
        let location = span_to_location(left.span);
        let right_val = self.eval_value(right)?;

        // For compound assignment, get current value and apply operation
        let new_val = if *op != AssignOp::Assign {
            let current = self.eval_expr(left)?;
            let bin_op = match op {
                AssignOp::AddAssign => BinaryOp::Add,
                AssignOp::SubAssign => BinaryOp::Sub,
                AssignOp::MulAssign => BinaryOp::Mul,
                AssignOp::DivAssign => BinaryOp::Div,
                AssignOp::ModAssign => BinaryOp::Mod,
                AssignOp::AndAssign => BinaryOp::BitAnd,
                AssignOp::OrAssign => BinaryOp::BitOr,
                AssignOp::XorAssign => BinaryOp::BitXor,
                AssignOp::ShlAssign => BinaryOp::Shl,
                AssignOp::ShrAssign => BinaryOp::Shr,
                AssignOp::UshrAssign => BinaryOp::Ushr,
                AssignOp::Assign => unreachable!(),
            };
            let (current, right_val) = if bin_op == BinaryOp::Add {
                (self.type_as_text(current), self.type_as_text(right_val))
            } else {
                (current, right_val)
            };
            ast_bridge::apply_binary_op(&bin_op, &current, &right_val, location)?
        } else {
            right_val
        };

        self.assign_place(left, new_val, location)
    }

    /// Stores `new_val` in the place `left` names.
    fn assign_place(
        &mut self,
        left: &Expr,
        new_val: MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let watching = super::parallel::tracing() && !super::parallel::aborted();
        let result = self.assign_place_to(left, new_val, location);
        if watching && super::parallel::aborted() {
            let file = super::context_api::named_file(location.file_id)
                .map_or_else(|| format!("file {}", location.file_id), |(name, _)| name);
            super::parallel::note_reason(format!(
                "that abort was the assignment at {file} offset {}",
                location.byte_offset
            ));
        }
        result
    }

    fn assign_place_to(
        &mut self,
        left: &Expr,
        new_val: MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        match &left.kind {
            ExprKind::This => {
                self.env.set("this", new_val.clone());
                Ok(new_val)
            }

            ExprKind::Ident(name) => {
                let is_this_field = !self.env.contains(name)
                    && name != "__type__"
                    && matches!(
                        self.env.get("this"),
                        Some(MacroValue::Object(this)) if this.read().contains_key(name.as_str())
                    );
                if is_this_field && self.mutate_object_field("this", name, new_val.clone()) {
                    return Ok(new_val);
                }
                if !self.env.set(name, new_val.clone())
                    && !self.write_class_static(name, new_val.clone())
                {
                    // Variable doesn't exist yet — define it
                    self.env.define(name, new_val.clone());
                }
                Ok(new_val)
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                // Direct bindings write through to every alias.
                let base_var_name = match &base.kind {
                    ExprKind::This => Some("this"),
                    ExprKind::Ident(name) => Some(name.as_str()),
                    _ => None,
                };
                if let Some(var_name) = base_var_name {
                    if self.mutate_object_field(var_name, field, new_val.clone()) {
                        return Ok(new_val);
                    }
                }
                // Fallback: complex base expressions (e.g. a.b.field = value)
                let mut base_val = self.eval_expr(base)?;
                if base_val.set_field(field, new_val.clone()) {
                    Ok(new_val)
                } else {
                    Err(MacroError::TypeError {
                        message: format!(
                            "cannot assign field '{}' on {}",
                            field,
                            base_val.type_name()
                        ),
                        location,
                    })
                }
            }
            ExprKind::Index { expr: base, index } => {
                let base_val = self.eval_expr(base)?;
                let idx = self.eval_expr(index)?;
                match (base_val.underlying(), &idx) {
                    (MacroValue::Array(values), MacroValue::Int(i)) if *i >= 0 => {
                        let idx = *i as usize;
                        values.write(|values| {
                            if idx >= values.len() {
                                values.resize(idx + 1, MacroValue::Null);
                            }
                            values[idx] = new_val.clone();
                        });
                        Ok(new_val)
                    }
                    (MacroValue::Object(fields), _) => {
                        let key = idx.to_display_string();
                        fields.write(|fields| fields.insert(key, new_val.clone()));
                        Ok(new_val)
                    }
                    (MacroValue::Map(entries), key) => {
                        let key = key.clone();
                        entries.write(|entries| {
                            MacroValue::insert_map_entry(entries, key, new_val.clone())
                        });
                        Ok(new_val)
                    }
                    _ => Err(MacroError::TypeError {
                        message: "cannot index-assign on this type".to_string(),
                        location,
                    }),
                }
            }
            _ => Err(MacroError::TypeError {
                message: "invalid assignment target".to_string(),
                location,
            }),
        }
    }

    fn mutate_object_field(&mut self, name: &str, field: &str, value: MacroValue) -> bool {
        self.env
            .get(name)
            .is_some_and(|mut held| held.set_field(field, value))
    }

    /// `super.method(args)`: the parent of the running class declares `method`.
    fn call_super_method(
        &mut self,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let registry = self.class_registry.clone();
        let declared = registry.as_ref().and_then(|registry| {
            let owner = self.macro_class_stack.last()?;
            let parent = registry.parent_class(registry.find_executable_class(owner)?)?;
            registry.find_instance_method(&parent.qualified_name, method)
        });
        let Some(declared) = declared else {
            return Err(MacroError::TypeError {
                message: format!("super.{method}() without a parent method"),
                location,
            });
        };
        let this = self.env.get("this");
        self.invoke_method(declared, args, this, location)
    }

    /// Evaluate a function call
    fn eval_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // `f.bind(a, _, c)`: `_` leaves that argument to the bound function's caller.
        if let ExprKind::Field {
            expr: base, field, ..
        } = &callee.kind
            && field == "bind"
            && matches!(base.kind, ExprKind::Ident(_) | ExprKind::Field { .. })
            && let function @ MacroValue::Function(_) = self.eval_value(base)?
        {
            let mut bound = Vec::with_capacity(args.len());
            for arg in args {
                bound.push(match &arg.kind {
                    ExprKind::Ident(name) if name == "_" => None,
                    _ => Some(self.eval_value(arg)?),
                });
            }
            return Ok(MacroValue::bound_function(function, bound));
        }
        // `value.match(pattern)`: the argument is a pattern, never evaluated.
        // A String receiver keeps `EReg`-style matching as a method.
        if let ExprKind::Field {
            expr: base, field, ..
        } = &callee.kind
            && field == "match"
            && args.len() == 1
        {
            let base_val = self.eval_expr(base)?;
            if matches!(
                base_val.underlying(),
                MacroValue::Enum(..) | MacroValue::Type(_)
            ) || matches!(base_val.underlying(),MacroValue::Object(object) if object.read().contains_key("kind") && object.read().contains_key("__args__"))
            {
                let pattern = pattern_of_expr(&args[0]);
                self.env.push_scope();
                let matched = self.match_pattern(&base_val, &pattern);
                self.env.pop_scope();
                return Ok(MacroValue::Bool(matched?));
            }
        }
        // Evaluate arguments
        let statement = self.statement_callee == callee as *const Expr as usize;
        let mut arg_vals = Vec::with_capacity(args.len());
        for arg in args {
            arg_vals.push(self.eval_value(arg)?);
        }
        // A push whose new length nobody reads can be left to the committer
        // when the array is not the iteration's own.
        if statement
            && self.speculating_loop
            && let ExprKind::Field {
                expr: base, field, ..
            } = &callee.kind
            && field == "push"
            && matches!(
                base.kind,
                ExprKind::Ident(_) | ExprKind::This | ExprKind::Field { .. }
            )
            && let Ok(receiver) = self.eval_expr(base)
            && let MacroValue::Array(array) = receiver.underlying()
            && super::transaction::defer_push(array, arg_vals.clone())
        {
            return Ok(MacroValue::Null);
        }
        self.call_resolved(callee, Some(args), arg_vals, location)
    }

    /// A call that is not a special form, once its arguments are values. `args`
    /// is the call's syntax where there is any.
    pub(crate) fn call_resolved(
        &mut self,
        callee: &Expr,
        args: Option<&[Expr]>,
        arg_vals: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // Check for built-in functions first
        match &callee.kind {
            ExprKind::Super => {
                let parent = self
                    .macro_class_stack
                    .last()
                    .and_then(|owner| {
                        let registry = self.class_registry.as_ref()?;
                        Some(
                            registry
                                .parent_class(registry.find_executable_class(owner)?)?
                                .qualified_name
                                .clone(),
                        )
                    })
                    .ok_or_else(|| MacroError::TypeError {
                        message: "super() without a parent constructor".into(),
                        location,
                    })?;
                return self.run_parent_constructor(&parent, arg_vals, location);
            }

            // `super.method(...)` runs the parent class's method on `this`.
            ExprKind::Field {
                expr: base, field, ..
            } if matches!(base.kind, ExprKind::Super) => {
                return self.call_super_method(field, arg_vals, location);
            }

            ExprKind::Ident(name) => {
                if let Some(result) = self.try_builtin(name, &arg_vals, location)? {
                    return Ok(result);
                }
                // Look up in environment
                if let Some(func_val) = self.env.get(name) {
                    return self.call_value(func_val, arg_vals, location);
                }
                if let Some(value) = self.env.get("this").and_then(|this| {
                    this.as_object()
                        .and_then(|object| object.get(name).cloned())
                }) {
                    return self.call_value(value, arg_vals, location);
                }
                let abstract_owner = self
                    .macro_class_stack
                    .last()
                    .filter(|owner| {
                        self.class_registry
                            .as_ref()
                            .and_then(|registry| registry.find_executable_class(owner))
                            .is_some_and(|class| {
                                class.abstract_decl.is_some()
                                    && class.instance_methods.contains_key(name)
                            })
                    })
                    .cloned();
                if let Some(owner) = abstract_owner
                    && let Some(this) = self.env.get("this")
                {
                    return self.invoke_abstract(&owner, this, name, arg_vals, location);
                }
                let imported = self
                    .import_map
                    .get(WILDCARD_OWNERS_KEY)
                    .map(|owners| owners.split('\n').map(str::to_string).collect::<Vec<_>>())
                    .unwrap_or_default();
                for owner in imported {
                    if let Some(value) = self.try_static_call(&owner, name, &arg_vals, location)? {
                        return Ok(value);
                    }
                }
                // A sibling method of the running instance method.
                if let Some((this, _)) = self.this_with_method(name) {
                    return self.object_method(&this, name, arg_vals, location);
                }
                // Look up as a sibling static method of the class whose macro
                // is currently executing. This lets a macro body call helper
                // functions defined in the same class (e.g. `tink.Json.parse`
                // internally calls `parseValue`).
                if let Some(class_name) = self.macro_class_stack.last().cloned() {
                    if let Some(result) =
                        self.try_static_call(&class_name, name, &arg_vals, location)?
                    {
                        return Ok(result);
                    }
                }
                if let Some((owner, member)) = self.static_field_import(name)
                    && let Some(result) =
                        self.try_static_call(&owner, &member, &arg_vals, location)?
                {
                    return Ok(result);
                }
                // Unqualified registry lookup must not shadow the current class.
                if let Some(macro_def) = self.registry.find_macro_by_name(name).cloned() {
                    return self.call_macro_def(&macro_def, arg_vals, location);
                }
                // Enum-constructor style call from haxe.macro.Expr:
                // `FFun({args:[], ret:..., expr:...})` should produce
                // `{kind: "FFun", args:[], ret:..., expr:...}` so the
                // build-macro consumer (`value_to_class_field`) can read
                // the variant tag through the nested `kind` field.
                // haxe.macro.Expr's own enums -- ExprDef and Constant -- are
                // built as MacroValue::Enum, matching what expr_kind_to_value
                // produces when a macro DESTRUCTURES an Expr. Only the object
                // form above existed, which is the shape build macros read, so a
                // macro could take an Expr apart and not put one back together.
                // An enum of the macro's own scope comes before haxe.macro's.
                if let Some((owner, arity)) =
                    self.expected_constructor(callee, name).or_else(|| {
                        (!self.expects_macro_enum(callee))
                            .then(|| self.user_enum_constructor(name))
                            .flatten()
                    })
                    && arg_vals.len() <= arity
                {
                    return self.enum_value(&owner, name, arg_vals, location);
                }
                if let Some((enum_name, variant)) = expr_enum_ctor(name)
                    && !self.names_complex_type(None, name)
                {
                    return self.enum_value(enum_name, variant, arg_vals, location);
                }
                if let Some(tag) = enum_ctor_tag(name) {
                    return Ok(build_enum_ctor_value(tag, &arg_vals));
                }
                if let Some((owner, arity)) = self.scoped_enum_constructor(name)
                    && arg_vals.len() <= arity
                {
                    return self.enum_value(&owner, name, arg_vals, location);
                }
                if let Some(owner) = self.constructor_by_arguments(name, &arg_vals) {
                    return self.enum_value(&owner, name, arg_vals, location);
                }
                // An unqualified call may be a static brought in by
                // `import Some.Class.*`. Tried last, so a local, a parameter or
                // a builtin still wins, and in import order.
                if let Some(owners) = self.import_map.get(WILDCARD_OWNERS_KEY) {
                    let owners: Vec<String> = owners.lines().map(|s| s.to_string()).collect();
                    for owner in owners {
                        if let Some(result) =
                            self.try_static_call(&owner, name, &arg_vals, location)?
                        {
                            return Ok(result);
                        }
                    }
                }
                Err(MacroError::UndefinedVariable {
                    name: name.clone(),
                    location,
                })
            }
            ExprKind::Field {
                expr: base, field, ..
            } if (expr_enum_ctor(field).is_some() || enum_ctor_tag(field).is_some())
                && path_ends_with_expr_enum(base)
                && !self.names_user_enum(base) =>
            {
                // `ExprDef.EConst(...)` and `Constant.CIdent(...)`: the same
                // constructors as above, written qualified.
                let arg_vals = match args {
                    Some(args) => {
                        let mut values = Vec::with_capacity(args.len());
                        for a in args {
                            values.push(self.eval_expr(a)?);
                        }
                        values
                    }
                    None => arg_vals,
                };
                let qualifier = extract_qualified_call(base, "").map(|(path, _)| path);
                let Some((enum_name, variant)) = expr_enum_ctor(field)
                    .filter(|_| !self.names_complex_type(qualifier.as_deref(), field))
                else {
                    let tag = enum_ctor_tag(field).unwrap_or_default();
                    return Ok(build_enum_ctor_value(tag, &arg_vals));
                };
                self.enum_value(enum_name, variant, arg_vals, location)
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                // Check for static class calls: Class.method(...) or qualified.path.Class.method(...)
                if let ExprKind::Ident(class_name) = &base.kind {
                    if let Some(receiver) = self
                        .env
                        .get(class_name)
                        .or_else(|| self.env.get("this")?.as_object()?.get(class_name).cloned())
                    {
                        if let Some(result) = receiver.mutate_map(field, &arg_vals) {
                            return Ok(result);
                        }
                        return self
                            .method_call_in_place(base, &receiver, field, arg_vals, location);
                    }
                    // Simple: Context.parse(...)
                    if let Some(result) =
                        self.try_static_call(class_name, field, &arg_vals, location)?
                    {
                        return Ok(result);
                    }
                } else if let Some((qualified_class, method_name)) =
                    extract_qualified_call(base, field)
                {
                    // Qualified: haxe.macro.Context.parse(...)
                    if let Some(result) =
                        self.try_static_call(&qualified_class, method_name, &arg_vals, location)?
                    {
                        return Ok(result);
                    }
                }

                // Method call: base.field(args)
                let base_val = self.eval_expr(base)?;
                if let Some(result) = base_val.mutate_map(field, &arg_vals) {
                    return Ok(result);
                }
                self.method_call_in_place(base, &base_val, field, arg_vals, location)
            }
            _ => {
                // Evaluate callee as expression (e.g., function variable)
                let func_val = self.eval_expr(callee)?;
                self.call_value(func_val, arg_vals, location)
            }
        }
    }

    /// Call a MacroValue::Function
    /// `macro class ...` at macro time: a TypeDefinition whose fields have
    /// the object shape build macros return, their expressions reified.
    fn type_definition_value(
        &mut self,
        decl: &parser::TypeDeclaration,
    ) -> Result<MacroValue, MacroError> {
        let (name, fields) = match decl {
            parser::TypeDeclaration::Class(c) => (c.name.clone(), c.fields.clone()),
            parser::TypeDeclaration::Interface(i) => (i.name.clone(), i.fields.clone()),
            parser::TypeDeclaration::Typedef(t) => (t.name.clone(), Vec::new()),
            _ => (String::new(), Vec::new()),
        };
        let declared_at = match decl {
            parser::TypeDeclaration::Class(c) => c.span,
            parser::TypeDeclaration::Interface(i) => i.span,
            _ => parser::Span::default(),
        };
        let name = ReificationEngine::process_name(&name, &self.env, declared_at)?;
        let string = |v: &str| MacroValue::String(Arc::from(v));
        let mut values = Vec::with_capacity(fields.len());
        for field in &fields {
            let mut access = Vec::new();
            match field.access {
                Some(parser::Access::Public) => access.push(string("Public")),
                Some(parser::Access::Private) => access.push(string("Private")),
                None => {}
            }
            for m in &field.modifiers {
                access.push(string(match m {
                    parser::Modifier::Static => "Static",
                    parser::Modifier::Inline => "Inline",
                    parser::Modifier::Macro => "Macro",
                    parser::Modifier::Dynamic => "Dynamic",
                    parser::Modifier::Override => "Override",
                    parser::Modifier::Final => "Final",
                    parser::Modifier::Extern => "Extern",
                    parser::Modifier::Overload => "Overload",
                }));
            }
            let (field_name, kind_tag, expr) = match &field.kind {
                parser::ClassFieldKind::Var { name, expr, .. }
                | parser::ClassFieldKind::Final { name, expr, .. } => {
                    (name.clone(), "FVar", expr.clone())
                }
                parser::ClassFieldKind::Property { name, .. } => (name.clone(), "FProp", None),
                parser::ClassFieldKind::Function(func) => {
                    (func.name.clone(), "FFun", func.body.as_deref().cloned())
                }
            };
            let field_name = ReificationEngine::process_name(&field_name, &self.env, field.span)?;
            let type_hint = match &field.kind {
                parser::ClassFieldKind::Var { type_hint, .. }
                | parser::ClassFieldKind::Final { type_hint, .. }
                | parser::ClassFieldKind::Property { type_hint, .. } => type_hint.as_ref(),
                _ => None,
            };
            let field_type = type_hint
                .map(|ty| ReificationEngine::reify_type(ty, &self.env))
                .transpose()?;
            // A function's parameters and declared return type ride along.
            let signature = match &field.kind {
                parser::ClassFieldKind::Function(func) => {
                    let mut args = Vec::with_capacity(func.params.len());
                    for param in &func.params {
                        let argument = super::expr_adt::arg_value(param);
                        if let (Some(ty), MacroValue::Object(fields)) =
                            (&param.type_hint, &argument)
                        {
                            let reified = ReificationEngine::reify_type(ty, &self.env)?;
                            fields.write(|fields| {
                                fields.insert("type".to_string(), reified);
                            });
                        }
                        args.push(argument);
                    }
                    let ret = match &func.return_type {
                        Some(ty) => ReificationEngine::reify_type(ty, &self.env)?,
                        None => MacroValue::Null,
                    };
                    let params = func
                        .type_params
                        .iter()
                        .map(super::expr_adt::type_param_value)
                        .collect();
                    Some((args, ret, params))
                }
                _ => None,
            };
            let expr = match expr {
                Some(e) => self.reify_expression(e)?,
                None => MacroValue::Null,
            };
            let mut kind = ObjectFields::new();
            kind.insert("kind".to_string(), string(kind_tag));
            kind.insert("expr".to_string(), expr);
            if let Some(ty) = field_type {
                kind.insert("type".to_string(), ty);
            }
            if let Some((args, ret, params)) = signature {
                kind.insert("args".to_string(), MacroValue::array(args));
                kind.insert("ret".to_string(), ret);
                kind.insert("params".to_string(), MacroValue::array(params));
            }
            let mut value = ObjectFields::new();
            value.insert("name".to_string(), string(&field_name));
            value.insert("access".to_string(), MacroValue::array(access));
            value.insert("kind".to_string(), MacroValue::object(kind));
            value.insert("doc".to_string(), MacroValue::Null);
            value.insert("meta".to_string(), MacroValue::array(Vec::new()));
            value.insert(
                "pos".to_string(),
                MacroValue::Position(span_to_location(field.span)),
            );
            values.push(MacroValue::object(value));
        }
        let complex = super::expr_adt::complex_type_of;
        let type_path = |t: &parser::Type| match complex(t) {
            MacroValue::Enum(_, variant, payload) if &*variant == "TPath" => {
                payload.first().cloned().unwrap_or(MacroValue::Null)
            }
            _ => MacroValue::Null,
        };
        let array = |items: Vec<MacroValue>| MacroValue::array(items);
        let flag = MacroValue::Bool;
        // `TDClass(superClass, interfaces, isInterface, isFinal, isAbstract)`.
        let (type_params, kind) = match decl {
            parser::TypeDeclaration::Class(c) => (
                c.type_params.as_slice(),
                Some(vec![
                    c.extends.as_ref().map_or(MacroValue::Null, type_path),
                    array(c.implements.iter().map(type_path).collect()),
                    flag(false),
                    flag(c.modifiers.contains(&parser::Modifier::Final)),
                    flag(c.is_abstract),
                ]),
            ),
            parser::TypeDeclaration::Interface(i) => (
                i.type_params.as_slice(),
                Some(vec![
                    MacroValue::Null,
                    array(i.extends.iter().map(type_path).collect()),
                    flag(true),
                    flag(false),
                    flag(false),
                ]),
            ),
            parser::TypeDeclaration::Typedef(t) => (t.type_params.as_slice(), None),
            _ => (&[][..], None),
        };
        let params = type_params
            .iter()
            .map(super::expr_adt::type_param_value)
            .collect();
        let mut td = ObjectFields::new();
        td.insert("pack".to_string(), MacroValue::array(Vec::new()));
        td.insert("name".to_string(), string(&name));
        td.insert("fields".to_string(), MacroValue::array(values));
        td.insert("params".to_string(), array(params));
        if let Some(payload) = kind {
            td.insert(
                "kind".to_string(),
                MacroValue::Enum(
                    Arc::from("TypeDefKind"),
                    Arc::from("TDClass"),
                    Arc::new(payload),
                ),
            );
        }
        td.insert("isExtern".to_string(), flag(false));
        td.insert("doc".to_string(), MacroValue::Null);
        td.insert("meta".to_string(), MacroValue::array(Vec::new()));
        td.insert("pos".to_string(), MacroValue::Null);
        Ok(MacroValue::object(td))
    }

    /// ExprTools.map / iter / toString over an expression value.
    fn expr_tools(
        &mut self,
        method: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let e = args.first().cloned().unwrap_or(MacroValue::Null);
        if method == "toString" {
            let printed = super::printer::Printer::new().print_expr(&e);
            return Ok(MacroValue::String(Arc::from(printed.as_str())));
        }
        let f = args.get(1).cloned().unwrap_or(MacroValue::Null);
        // Preserve ExprDef records: converting grouped EVars to the parser AST
        // introduces a block that would visit the same declaration again.
        let (def, pos) = match &e {
            MacroValue::Object(fields) if is_expr_value(&e) => (
                fields
                    .read()
                    .get("expr")
                    .cloned()
                    .unwrap_or(MacroValue::Null),
                fields
                    .read()
                    .get("pos")
                    .cloned()
                    .unwrap_or(MacroValue::Null),
            ),
            _ => {
                let expr = super::expr_adt::expr_of(&e, parser::Span::default());
                (
                    ast_bridge::expr_kind_to_value(&expr.kind, expr.span),
                    MacroValue::Position(span_to_location(expr.span)),
                )
            }
        };
        let MacroValue::Enum(enum_name, variant, def_args) = &def else {
            return Ok(if method == "map" { e } else { MacroValue::Null });
        };
        let mut mapped = Vec::with_capacity(def_args.len());
        for arg in def_args.iter() {
            mapped.push(self.map_child_exprs(arg, &f, location)?);
        }
        if method == "iter" {
            return Ok(MacroValue::Null);
        }
        let rebuilt = MacroValue::Enum(enum_name.clone(), variant.clone(), Arc::new(mapped));
        if let MacroValue::Expr(original) = &e {
            return Ok(MacroValue::expr(super::expr_adt::expr_of(
                &rebuilt,
                original.peek().span,
            )));
        }
        Ok(MacroValue::object(ObjectFields::from([
            ("expr".into(), rebuilt),
            ("pos".into(), pos),
        ])))
    }

    /// Every expression directly inside `v` passed through `f`; types and
    /// metadata parameters are left as they are, as ExprTools.map leaves them.
    fn map_child_exprs(
        &mut self,
        v: &MacroValue,
        f: &MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        Ok(match v {
            MacroValue::Expr(_) => self.call_value(f.clone(), vec![v.clone()], location)?,
            MacroValue::Object(m) if is_expr_value(v) && m.read().contains_key("expr") => {
                self.call_value(f.clone(), vec![v.clone()], location)?
            }
            MacroValue::Enum(e, _, _) if matches!(&**e, "ComplexType" | "TypeParam") => v.clone(),
            MacroValue::Enum(e, name, args) => {
                let mut out = Vec::with_capacity(args.len());
                for a in args.iter() {
                    out.push(self.map_child_exprs(a, f, location)?);
                }
                MacroValue::Enum(e.clone(), name.clone(), Arc::new(out))
            }
            MacroValue::Array(items) => {
                let mut out = Vec::with_capacity(items.read().len());
                for a in items.read().iter() {
                    out.push(self.map_child_exprs(a, f, location)?);
                }
                MacroValue::array(out)
            }
            // A metadata entry: its parameters are not sub-expressions.
            MacroValue::Object(m)
                if m.read().len() == 3
                    && m.read().contains_key("name")
                    && m.read().contains_key("params") =>
            {
                v.clone()
            }
            MacroValue::Object(m) => {
                let mut out = ObjectFields::new();
                for (k, a) in m.read().iter() {
                    let mapped = if matches!(k.as_str(), "type" | "ret" | "params" | "meta") {
                        a.clone()
                    } else {
                        self.map_child_exprs(a, f, location)?
                    };
                    out.insert(k.clone(), mapped);
                }
                MacroValue::object(out)
            }
            other => other.clone(),
        })
    }

    pub(crate) fn call_value(
        &mut self,
        func: MacroValue,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        match &func {
            MacroValue::Function(macro_func) => self.call_function(macro_func, args, location),
            // A `@:callable` abstract calls what it wraps.
            MacroValue::Abstract(_, inner) => self.call_value((**inner).clone(), args, location),
            _ => Err(MacroError::TypeError {
                message: format!("cannot call {}", func.type_name()),
                location,
            }),
        }
    }

    /// Stops a loop whose macro has run past its time budget.
    fn check_budget(&self, at: &Expr) -> Result<(), MacroError> {
        if super::budget::exhausted() {
            return Err(MacroError::TimeBudgetExceeded {
                location: span_to_location(at.span),
            });
        }
        Ok(())
    }

    /// Execute a MacroFunction with given arguments
    fn call_function(
        &mut self,
        func: &Arc<MacroFunction>,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if super::budget::exhausted() {
            return Err(MacroError::TimeBudgetExceeded { location });
        }
        let _profile = super::profile::enter(&func.name);
        if let Some((owner, method)) = &func.static_target {
            let found = match self.try_static_call(owner, method, &args, location)? {
                Some(value) => Some(value),
                None => self.enum_tools_call(owner, method, &args, location)?,
            };
            return found.ok_or_else(|| MacroError::TypeError {
                message: format!("Class {owner} has no static method '{method}'"),
                location,
            });
        }
        self.call_depth += 1;
        if self.call_depth > self.max_call_depth {
            self.call_depth -= 1;
            return Err(MacroError::RecursionLimitExceeded {
                macro_name: func.name.clone(),
                depth: self.call_depth,
                max_depth: self.max_call_depth,
                location,
            });
        }

        let context = func.context.clone().or_else(|| {
            func.name.rsplit_once('.').and_then(|(class, method)| {
                let registry = self.class_registry.as_ref()?;
                registry.find_static_method(class, method)?;
                let info = registry.find_class(class)?;
                Some(super::value::MacroFunctionContext {
                    owner: Some(Arc::from(class)),
                    imports: info.imports.clone(),
                    source_file: Some(Arc::from(info.source_file.as_str())),
                })
            })
        });
        let previous_context = context.map(|context| {
            self.macro_class_stack
                .push(context.owner.unwrap_or_else(|| Arc::from("")));
            (
                std::mem::replace(&mut self.import_map, context.imports),
                std::mem::replace(&mut self.source_file, context.source_file),
            )
        });

        let result = self.run_body(
            Some(func),
            &func.params,
            &func.body,
            func.return_type.as_ref(),
            &func.captures,
            None,
            args,
            location,
        );
        if let Some((imports, source)) = previous_context {
            self.import_map = imports;
            self.source_file = source;
            self.macro_class_stack.pop();
        }
        self.call_depth -= 1;
        result
    }

    /// Run `body` in a fresh frame with `captures`, `this` and `args` bound.
    /// `named` is the function value itself, bound under its own name when local.
    #[allow(clippy::too_many_arguments)]
    fn run_body(
        &mut self,
        named: Option<&Arc<MacroFunction>>,
        params: &[MacroParam],
        body: &Arc<Expr>,
        return_type: Option<&parser::Type>,
        captures: &BTreeMap<String, super::environment::VariableBinding>,
        this: Option<&super::environment::VariableBinding>,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if self.scheduler.is_some()
            && captures.is_empty()
            && let Some(chunk) = self.tier_up(
                body,
                params,
                named.map(|function| function.as_ref()),
                this.is_some(),
            )
        {
            return self.run_compiled(
                named,
                params,
                &chunk,
                return_type,
                return_type.and_then(Primitive::of),
                args,
                this,
                location,
            );
        }
        // Set up function scope with captures and parameters
        self.call_frames.push(std::mem::take(&mut self.env));
        self.env.push_scope();

        // Restore captured variables; a speculation holds copies of another
        // thread's, which it may read and not assign.
        let foreign = super::parallel::in_speculation()
            && named.is_none_or(|function| function.owner != super::parallel::owner());
        for (name, value) in captures {
            if foreign {
                let held = value.lock().expect("macro variable lock poisoned").clone();
                super::transaction::note_variable(value, &held);
                self.env.define_foreign(name, held);
            } else {
                self.env.define_binding(name, value.clone());
            }
        }
        if let Some(this) = this {
            self.env.define_binding("this", Arc::clone(this));
        }

        if let Some(func) = named {
            if !func.name.is_empty() && !func.name.contains('.') && !func.name.starts_with('<') {
                self.env
                    .define(&func.name, MacroValue::Function(Arc::clone(func)));
            }
        }

        // Bind parameters (use define_owned to avoid &str → to_string() allocation).
        // Default-value evaluation can fail; that error must NOT short-circuit
        // before pop_scope, or we'd leak the function scope.
        let mut bind_err: Option<MacroError> = None;
        for (i, param) in params.iter().enumerate() {
            // An omitted or null argument takes the parameter's default.
            let value = if param.rest {
                MacroValue::array(args.get(i..).unwrap_or_default().to_vec())
            } else if let Some(arg) = args
                .get(i)
                .filter(|a| param.default_value.is_none() || !matches!(a, MacroValue::Null))
            {
                arg.clone()
            } else if let Some(default) = &param.default_value {
                match self.eval_expr(default) {
                    Ok(v) => v,
                    Err(e) => {
                        bind_err = Some(e);
                        break;
                    }
                }
            } else {
                MacroValue::Null
            };
            match self.coerce_param(value, param.primitive, param.type_hint.as_ref(), location) {
                Ok(value) => self.env.define_owned(param.name.clone(), value),
                Err(error) => {
                    bind_err = Some(error);
                    break;
                }
            }
        }

        let result = if let Some(e) = bind_err {
            Err(e)
        } else {
            // Execute body
            match self.eval_expr(body) {
                Ok(val) => Ok(val),
                Err(MacroError::Return { value }) => {
                    Ok(value.map(|v| *v).unwrap_or(MacroValue::Null))
                }
                Err(e) => Err(e),
            }
        };

        let result = result.and_then(|value| self.coerce_value(value, return_type, location));
        self.env = self.call_frames.pop().unwrap();
        result
    }

    /// The bytecode for `body`, once it has been called often enough and the
    /// compiler can express it.
    fn tier_up(
        &mut self,
        body: &Arc<Expr>,
        params: &[MacroParam],
        named: Option<&MacroFunction>,
        instance: bool,
    ) -> Option<Arc<super::bytecode::Chunk>> {
        let threshold = self.scheduler.as_ref()?.threshold;
        let key = Arc::as_ptr(body) as usize;
        let entry = self.tiered.entry(key).or_insert_with(|| TieredBody {
            _body: Arc::clone(body),
            tier: BodyTier::Cold(0),
        });
        match &mut entry.tier {
            BodyTier::Compiled(chunk) => return Some(Arc::clone(chunk)),
            BodyTier::Interpreted => return None,
            BodyTier::Cold(calls) if *calls < threshold => {
                *calls += 1;
                return None;
            }
            BodyTier::Cold(_) => {}
        }
        let known = self.body_names.borrow().get(&key).cloned();
        let name = named
            .map(|function| function.name.as_str())
            .or(known.as_deref())
            .unwrap_or("<body>");
        let literal_defaults = params.iter().all(|param| {
            param.default_value.as_ref().is_none_or(|default| {
                matches!(
                    default.kind,
                    ExprKind::Int(_)
                        | ExprKind::Float(_)
                        | ExprKind::String(_)
                        | ExprKind::Bool(_)
                        | ExprKind::Null
                )
            })
        });
        let fields = if instance {
            let owner = self.macro_class_stack.last();
            owner
                .and_then(|owner| self.class_registry.as_ref()?.instance_field_names(owner))
                .map(Some)
        } else {
            Some(None)
        };
        let compiled = match fields {
            None => Err((
                "a method of something other than a class".to_string(),
                body.span,
            )),
            Some(_) if !literal_defaults => Err((
                "a default value that is not a literal".to_string(),
                body.span,
            )),
            Some(fields) => {
                let registry = self.class_registry.clone();
                let owner = self.macro_class_stack.last().cloned();
                let wildcard = self.import_map.get(WILDCARD_OWNERS_KEY).is_some();
                let instance = fields.is_some();
                let statics = move |method: &str| -> Option<InlineMethod> {
                    let (registry, owner) = (registry.as_ref()?, owner.as_ref()?);
                    // A wildcard import, or an instance method of the same name, is tried first.
                    if wildcard
                        || (instance && registry.find_instance_method(owner, method).is_some())
                    {
                        return None;
                    }
                    let declared = registry.find_static_method(owner, method)?;
                    declared.is_inline.then_some(())?;
                    let mut params = Vec::new();
                    for param in &declared.params {
                        if param.optional || param.rest || param.default_value.is_some() {
                            return None;
                        }
                        params.push((param.name.clone(), param.type_hint.clone()));
                    }
                    Some(InlineMethod {
                        params,
                        body: Arc::clone(&declared.body),
                        return_type: declared.return_type.clone(),
                    })
                };
                BytecodeCompiler::compile(name, params, body, fields, &statics)
                    .map_err(|error| (error.message, error.span))
            }
        };
        let tier = match compiled {
            Ok(chunk) => {
                vm_trace("compiled", name, &chunk.scoped_kinds().join(","));
                if vm_trace_on() {
                    for (at, insn) in chunk.code.iter().enumerate() {
                        vm_trace("code", name, &format!("{at} {insn:?}"));
                    }
                }
                for (site, reason) in &chunk.delegated {
                    vm_trace("delegated", name, &format!("{site} {reason}"));
                }
                BodyTier::Compiled(Arc::new(chunk))
            }
            Err((reason, span)) => {
                let file = self.source_file.as_deref().unwrap_or("?");
                vm_trace("refused", &format!("{name}@{file}:{}", span.start), &reason);
                BodyTier::Interpreted
            }
        };
        let chunk = match &tier {
            BodyTier::Compiled(chunk) => Some(Arc::clone(chunk)),
            _ => None,
        };
        if let Some(entry) = self.tiered.get_mut(&key) {
            entry.tier = tier;
        }
        chunk
    }

    /// The bytecode of the instance method `name` of `class`, once compiled.
    #[cfg(test)]
    fn method_chunk(&self, class: &str, name: &str) -> Option<Arc<super::bytecode::Chunk>> {
        let method = self
            .class_registry
            .as_ref()?
            .find_instance_method(class, name)?;
        self.prepared_method(method).chunk.get().cloned()
    }

    /// The bytecode of the macro `qualified_name`, once compiled.
    #[cfg(test)]
    fn macro_chunk(&self, qualified_name: &str) -> Option<Arc<super::bytecode::Chunk>> {
        let def = self.registry.get_macro(qualified_name)?;
        match self.tiered.get(&(Arc::as_ptr(&def.body) as usize))? {
            TieredBody {
                tier: BodyTier::Compiled(chunk),
                ..
            } => Some(Arc::clone(chunk)),
            _ => None,
        }
    }

    /// Whether the macro `qualified_name` runs as bytecode.
    #[cfg(test)]
    fn is_compiled(&self, qualified_name: &str) -> bool {
        self.registry.get_macro(qualified_name).is_some_and(|def| {
            matches!(
                self.tiered.get(&(Arc::as_ptr(&def.body) as usize)),
                Some(TieredBody {
                    tier: BodyTier::Compiled(_),
                    ..
                })
            )
        })
    }

    /// Run a compiled body the way `run_body` runs an interpreted one.
    fn run_compiled(
        &mut self,
        named: Option<&Arc<MacroFunction>>,
        params: &[MacroParam],
        chunk: &super::bytecode::Chunk,
        return_type: Option<&parser::Type>,
        return_primitive: Option<Primitive>,
        args: Vec<MacroValue>,
        this: Option<&super::environment::VariableBinding>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        vm_trace("run", &chunk.name, "");
        self.call_frames.push(std::mem::take(&mut self.env));
        self.env.push_scope();
        if let Some(this) = this {
            self.env.define_binding("this", Arc::clone(this));
        }
        if let Some(func) = named
            && !func.name.is_empty()
            && !func.name.contains('.')
            && !func.name.starts_with('<')
        {
            self.env
                .define(&func.name, MacroValue::Function(Arc::clone(func)));
        }
        let this = this.map(|this| this.lock().expect("macro variable lock poisoned").clone());
        let result = self.run_compiled_frame(
            params,
            chunk,
            return_type,
            return_primitive,
            args,
            this,
            location,
        );
        self.env = self.call_frames.pop().unwrap();
        result
    }

    fn run_compiled_frame(
        &mut self,
        params: &[MacroParam],
        chunk: &super::bytecode::Chunk,
        return_type: Option<&parser::Type>,
        return_primitive: Option<Primitive>,
        mut values: Vec<MacroValue>,
        this: Option<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // The arguments become the parameters in place: each position takes
        // its argument, its default, or null, and extra arguments are dropped.
        for (index, param) in params.iter().enumerate() {
            if let Some(primitive) = param.primitive
                && let Some(given) = values.get(index)
                && !param.rest
                && primitive.accepts(given)
                && (param.default_value.is_none() || !matches!(given, MacroValue::Null))
                && !self.primitives_shadowed()
            {
                continue;
            }
            let value = if param.rest {
                MacroValue::array(values.get(index..).unwrap_or_default().to_vec())
            } else if index < values.len()
                && (param.default_value.is_none() || !matches!(values[index], MacroValue::Null))
            {
                std::mem::replace(&mut values[index], MacroValue::Null)
            } else if let Some(default) = &param.default_value {
                self.eval_expr(default)?
            } else {
                MacroValue::Null
            };
            let value =
                self.coerce_param(value, param.primitive, param.type_hint.as_ref(), location)?;
            if index < values.len() {
                values[index] = value;
            } else {
                values.push(value);
            }
        }
        values.truncate(params.len());
        let mut vm = self.vms.pop().unwrap_or_default();
        let result = vm.execute(self, chunk, values, this);
        if self.vms.len() < MAX_IDLE_VMS {
            self.vms.push(vm);
        }
        let value = result?;
        self.coerce_param(value, return_primitive, return_type, location)
    }

    /// `coerce_value`, skipping the lookup for a value that is already the
    /// basic type the hint names.
    fn coerce_param(
        &mut self,
        value: MacroValue,
        primitive: Option<Primitive>,
        ty: Option<&parser::Type>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if let Some(primitive) = primitive
            && primitive.accepts(&value)
            && !self.primitives_shadowed()
        {
            return Ok(value);
        }
        self.coerce_value(value, ty, location)
    }

    /// Whether an import in scope names a type like a basic one.
    fn primitives_shadowed(&mut self) -> bool {
        if let Some((imports, shadowed)) = &self.primitive_shadow
            && Arc::ptr_eq(imports, &self.import_map)
        {
            return *shadowed;
        }
        let shadowed = Primitive::NAMES
            .iter()
            .any(|name| self.import_map.contains_key(*name));
        self.primitive_shadow = Some((Arc::clone(&self.import_map), shadowed));
        shadowed
    }

    /// A declared method run through its prepared form; `this` is its instance.
    pub(super) fn invoke_method(
        &mut self,
        method: &MethodInfo,
        args: Vec<MacroValue>,
        this: Option<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let prepared = self.prepared_method(method);
        if this.is_some()
            && let Some(record) = &self.record
            && record.depth == self.call_depth
            && record.name == method.name
        {
            *record.target.lock().expect("call record lock poisoned") =
                Some((Arc::clone(&prepared), true));
        }
        let cell = this
            .as_ref()
            .map(|value| Arc::new(std::sync::Mutex::new(value.clone())));
        let result = self.call_prepared(&prepared, args, cell.as_ref(), location);
        let updated = cell.map(|cell| cell.lock().expect("macro variable lock poisoned").clone());
        self.updated_this = None;
        if let Some((old, new)) = this.zip(updated) {
            if !old.haxe_equals(&new) {
                self.updated_this = Some(new);
            }
        }
        result
    }

    fn call_prepared(
        &mut self,
        method: &PreparedMethod,
        args: Vec<MacroValue>,
        this: Option<&super::environment::VariableBinding>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.call_prepared_in(method, args, this, location, false)
    }

    /// `call_prepared`; `same_scope` says the running class, imports and
    /// source file already are the method's, so they are not switched.
    fn call_prepared_in(
        &mut self,
        method: &PreparedMethod,
        args: Vec<MacroValue>,
        this: Option<&super::environment::VariableBinding>,
        location: SourceLocation,
        same_scope: bool,
    ) -> Result<MacroValue, MacroError> {
        if super::budget::exhausted() {
            return Err(MacroError::TimeBudgetExceeded { location });
        }
        let args = self.align_optional_arguments(&method.params, args);
        let _profile = super::profile::enter(&method.name);
        self.call_depth += 1;
        if self.call_depth > self.max_call_depth {
            self.call_depth -= 1;
            return Err(MacroError::RecursionLimitExceeded {
                macro_name: method.name.clone(),
                depth: self.call_depth,
                max_depth: self.max_call_depth,
                location,
            });
        }
        let previous_context = method.class.as_ref().filter(|_| !same_scope).map(|class| {
            self.macro_class_stack.push(Arc::clone(&class.owner));
            (
                std::mem::replace(&mut self.import_map, Arc::clone(&class.imports)),
                self.source_file.replace(Arc::clone(&class.source_file)),
            )
        });
        let result = if let Some(chunk) = method.chunk.get() {
            self.run_compiled(
                None,
                &method.params,
                chunk,
                method.return_type.as_ref(),
                method.return_primitive,
                args,
                this,
                location,
            )
        } else {
            let result = self.run_body(
                None,
                &method.params,
                &method.body,
                method.return_type.as_ref(),
                &BTreeMap::new(),
                this,
                args,
                location,
            );
            if let Some(TieredBody {
                tier: BodyTier::Compiled(chunk),
                ..
            }) = self.tiered.get(&(Arc::as_ptr(&method.body) as usize))
            {
                let _ = method.chunk.set(Arc::clone(chunk));
            }
            result
        };
        if let Some((imports, source)) = previous_context {
            self.import_map = imports;
            self.source_file = source;
            self.macro_class_stack.pop();
        }
        self.call_depth -= 1;
        result
    }

    /// The scope of the class `owner`, built once per class.
    fn prepared_class(&self, owner: &str) -> Option<Arc<PreparedClass>> {
        if let Some(prepared) = self.prepared_classes.borrow().get(owner) {
            return Some(Arc::clone(prepared));
        }
        let class = self
            .class_registry
            .as_ref()?
            .find_executable_class(owner)
            .map(|class| {
                Arc::new(PreparedClass {
                    owner: Arc::from(class.qualified_name.as_str()),
                    imports: Arc::clone(&class.imports),
                    source_file: Arc::from(class.source_file.as_str()),
                })
            })?;
        self.prepared_classes
            .borrow_mut()
            .insert(owner.to_string(), Arc::clone(&class));
        Some(class)
    }

    /// The prepared form of `method`, built once per method of the registry.
    fn prepared_method(&self, method: &MethodInfo) -> Arc<PreparedMethod> {
        let key = method as *const MethodInfo as usize;
        if let Some(prepared) = self.prepared_methods.borrow().get(&key) {
            return Arc::clone(prepared);
        }
        let class = self.prepared_class(&method.owner);
        let params: Vec<MacroParam> = method
            .params
            .iter()
            .map(MacroParam::from_function_param)
            .collect();
        let required = params
            .iter()
            .filter(|param| !param.optional && !param.rest && param.default_value.is_none())
            .count();
        let max_args = (!params.iter().any(|param| param.rest)).then_some(params.len());
        let prepared = Arc::new(PreparedMethod {
            name: format!("{}.{}", method.owner, method.name),
            class,
            params,
            body: Arc::clone(&method.body),
            return_primitive: method.return_type.as_ref().and_then(Primitive::of),
            return_type: method.return_type.clone(),
            required,
            max_args,
            chunk: std::sync::OnceLock::new(),
        });
        self.body_names.borrow_mut().insert(
            Arc::as_ptr(&method.body) as usize,
            Arc::from(prepared.name.as_str()),
        );
        self.prepared_methods
            .borrow_mut()
            .insert(key, Arc::clone(&prepared));
        prepared
    }

    /// Call a registered macro definition.
    ///
    /// A body that has become hot runs on the bytecode VM, from `run_body`.
    pub(crate) fn call_macro_def(
        &mut self,
        def: &super::registry::MacroDefinition,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let args: Vec<MacroValue> = args
            .into_iter()
            .enumerate()
            .map(|(i, arg)| def.bind_argument(i, arg))
            .collect();
        let func = MacroFunction {
            name: def.name.clone(),
            params: def.params.clone(),
            body: def.body.clone(),
            captures: std::collections::BTreeMap::new(),
            context: None,
            return_type: None,
            static_target: None,
            owner: super::parallel::owner(),
        };
        // Track the class that contains this macro so bare-identifier calls
        // in the body (e.g. `parseValue(...)` inside `tink.Json.parse`)
        // can resolve to sibling static helpers via the class registry.
        let class_name = def
            .qualified_name
            .rsplit_once('.')
            .map(|(cls, _)| cls.to_string());
        if let Some(cls) = &class_name {
            self.macro_class_stack.push(Arc::from(cls.as_str()));
        }
        let caller_source = self
            .source_file
            .replace(Arc::from(def.source_file.as_str()));
        let caller_imports = self.take_import_map();
        self.set_import_map(def.imports.clone());
        let result = self.call_function(&Arc::new(func), args, location);
        self.source_file = caller_source;
        self.set_import_map(caller_imports);
        if class_name.is_some() {
            self.macro_class_stack.pop();
        }
        result
    }

    /// Try to execute a built-in function
    fn try_builtin(
        &mut self,
        name: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        match name {
            "trace" => {
                super::parallel::refuse();
                let parts: Vec<String> = args.iter().map(|v| v.to_display_string()).collect();
                let msg = parts.join(", ");
                self.trace_output.push(msg);
                Ok(Some(MacroValue::Null))
            }
            _ => Ok(None),
        }
    }

    /// What a worker thread needs to run this interpreter's program: the
    /// program itself and none of the run state.
    pub(crate) fn seed(&self) -> ForkSeed {
        ForkSeed {
            registry: self.registry.clone(),
            import_map: Arc::clone(&self.import_map),
            class_registry: self.class_registry.clone(),
            compiler_defines: self.compiler_defines.clone(),
            source_file: self.source_file.clone(),
            local_imports: self.local_imports.clone(),
            local_class: self.local_class.clone(),
            macro_class_stack: self.macro_class_stack.clone(),
            threshold: self.scheduler.as_ref().map(|scheduler| scheduler.threshold),
            deadline: super::budget::deadline(),
            named_files: Arc::new(super::context_api::named_files_snapshot()),
        }
    }

    /// Runs `run` as a speculation: it changes nothing another thread can see,
    /// and gives a value only when it did nothing it may not. None means the
    /// caller has to do the work itself.
    pub(crate) fn speculate(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<MacroValue, MacroError>,
    ) -> Option<MacroValue> {
        let speculation = super::parallel::begin();
        let result = run(self);
        match result {
            Ok(value) if !speculation.aborted() => Some(value),
            _ => None,
        }
    }

    /// `func` applied to each of `items`, in order. When the policy allows it
    /// and the items take long enough, the work past the first few runs on
    /// worker threads. The result is the sequential one: a worker refuses
    /// anything but computing from what it was given, and everything from the
    /// first item it refused on is done here.
    fn apply_each(
        &mut self,
        func: &Arc<MacroFunction>,
        items: &[MacroValue],
        location: SourceLocation,
    ) -> Result<Vec<MacroValue>, MacroError> {
        const PROBE: usize = 4;
        let mut out = Vec::with_capacity(items.len());
        let policy = self.parallel;
        if policy.threads > 1
            && items.len() >= policy.minimum.max(PROBE + 1)
            && !super::parallel::in_speculation()
        {
            let started = std::time::Instant::now();
            for item in &items[..PROBE] {
                out.push(self.call_function(func, vec![item.clone()], location)?);
            }
            let rest = &items[PROBE..];
            let per_item = started.elapsed() / PROBE as u32;
            if per_item.saturating_mul(rest.len() as u32) >= policy.worth {
                let accepted = self.apply_in_parallel(func, rest, policy.threads, location);
                super::parallel::record(rest.len(), accepted.len());
                out.extend(accepted);
            }
        }
        for item in &items[out.len()..] {
            out.push(self.call_function(func, vec![item.clone()], location)?);
        }
        Ok(out)
    }

    /// The results for the longest run of leading `items` that workers
    /// computed without refusing.
    fn apply_in_parallel(
        &mut self,
        func: &Arc<MacroFunction>,
        items: &[MacroValue],
        threads: usize,
        location: SourceLocation,
    ) -> Vec<MacroValue> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let seed = self.seed();
        let chunk = (items.len() / (threads * 8)).max(1);
        let next = AtomicUsize::new(0);
        let refused = AtomicUsize::new(items.len());
        let finished = std::sync::Mutex::new(Vec::<(usize, Vec<MacroValue>)>::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let _ = std::thread::Builder::new()
                    .stack_size(WORKER_STACK)
                    .spawn_scoped(scope, || {
                        let mut worker = seed.interpreter();
                        loop {
                            let start = next.fetch_add(chunk, Ordering::Relaxed);
                            if start >= items.len() || start >= refused.load(Ordering::Relaxed) {
                                break;
                            }
                            let end = (start + chunk).min(items.len());
                            let mut values = Vec::with_capacity(end - start);
                            for item in &items[start..end] {
                                let value = worker.speculate(|worker| {
                                    worker.call_function(func, vec![item.clone()], location)
                                });
                                let Some(value) = value else {
                                    refused.fetch_min(start + values.len(), Ordering::Relaxed);
                                    worker = seed.interpreter();
                                    break;
                                };
                                values.push(value);
                            }
                            finished
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .push((start, values));
                        }
                    });
            }
        });
        let mut parts = finished
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        parts.sort_by_key(|(start, _)| *start);
        let mut out = Vec::new();
        for (start, values) in parts {
            if start != out.len() {
                break;
            }
            out.extend(values);
        }
        out
    }

    /// Take the current import map out, leaving an empty one.
    pub fn take_import_map(&mut self) -> Arc<BTreeMap<String, String>> {
        std::mem::take(&mut self.import_map)
    }

    /// Install an import map for the duration of a macro body.
    pub fn set_import_map(&mut self, map: impl Into<Arc<BTreeMap<String, String>>>) {
        self.import_map = map.into();
    }

    /// The variables the body of a function literal reads from its
    /// surroundings, worked out once per body.
    fn closure_free_vars(
        &self,
        body: &Arc<Expr>,
        params: &[MacroParam],
    ) -> Arc<std::collections::BTreeSet<String>> {
        let key = Arc::as_ptr(body) as usize;
        if let Some((_, known)) = self.closure_vars.borrow().get(&key) {
            return Arc::clone(known);
        }
        let free = Arc::new(get_free_vars_for_closure(body, params));
        // The entry holds the body, so its address names nothing else.
        self.closure_vars
            .borrow_mut()
            .insert(key, (Arc::clone(body), Arc::clone(&free)));
        free
    }

    /// An arrow function's body as a shared expression, copied once per site.
    fn arrow_body(&self, body: &Expr) -> Arc<Expr> {
        let key = body as *const Expr as usize;
        if let Some(known) = self.arrow_bodies.borrow().get(&key)
            && **known == *body
        {
            return Arc::clone(known);
        }
        let shared = Arc::new(body.clone());
        self.arrow_bodies
            .borrow_mut()
            .insert(key, Arc::clone(&shared));
        shared
    }

    /// The document `Xml.parse` makes of `text`, its nodes made by the
    /// standard library's own constructors; none where the Haxe parser has
    /// to run, for input it rejects or has no native reading for.
    fn parse_xml_natively(
        &mut self,
        text: &str,
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        let Some(nodes) = super::xml_parse::parse_document(text) else {
            return Ok(None);
        };
        let Some(document) = self.try_static_call("Xml", "createDocument", &[], location)? else {
            return Ok(None);
        };
        for node in &nodes {
            if !self.attach_xml(&document, node, location)? {
                return Ok(None);
            }
        }
        Ok(Some(document))
    }

    /// Makes `node` and what it holds, and adds it to `parent`; whether the
    /// standard library had the constructors to do so.
    fn attach_xml(
        &mut self,
        parent: &MacroValue,
        node: &super::xml_parse::XmlNode,
        location: SourceLocation,
    ) -> Result<bool, MacroError> {
        use super::xml_parse::XmlNode;
        let text = |value: &str| MacroValue::String(Arc::from(value));
        let (constructor, data) = match node {
            XmlNode::Element { name, .. } => ("createElement", name),
            XmlNode::PCData(data) => ("createPCData", data),
            XmlNode::CData(data) => ("createCData", data),
            XmlNode::Comment(data) => ("createComment", data),
            XmlNode::DocType(data) => ("createDocType", data),
            XmlNode::Instruction(data) => ("createProcessingInstruction", data),
        };
        let Some(child) = self.try_static_call("Xml", constructor, &[text(data)], location)? else {
            return Ok(false);
        };
        if let XmlNode::Element {
            attributes,
            children,
            ..
        } = node
        {
            for (key, value) in attributes {
                self.method_call(&child, "set", vec![text(key), text(value)], location)?;
            }
            for grandchild in children {
                if !self.attach_xml(&child, grandchild, location)? {
                    return Ok(false);
                }
            }
        }
        self.method_call(parent, "addChild", vec![child], location)?;
        Ok(true)
    }

    /// `a.b.C.member` or `Class.member` read as a class, a static variable
    /// or an argument-less enum constructor; none when it is neither.
    fn qualified_member(
        &mut self,
        expr: &Expr,
        base: &Expr,
        field: &str,
    ) -> Result<Option<MacroValue>, MacroError> {
        if let Some((path, _)) = extract_qualified_call(expr, "")
            && self
                .env
                .get(path.split('.').next().unwrap_or_default())
                .is_none()
            && let Some(name) = self.runtime_class_name(&path)
        {
            return Ok(Some(MacroValue::Class(Arc::from(name))));
        }
        // Abstract constants are read from their declarations even
        // though the abstract itself has no runtime Class value.
        if let Some((path, _)) = extract_qualified_call(base, "")
            && self
                .env
                .get(path.split('.').next().unwrap_or_default())
                .is_none()
        {
            let owner = self.resolve_class_name(&path);
            if let Some(value) = self.read_class_static(Some(&owner), field)? {
                return Ok(Some(value));
            }
            if let Some((owner, 0)) = self
                .class_registry
                .as_ref()
                .and_then(|registry| registry.enum_constructor(Some(&owner), field))
            {
                return Ok(Some(MacroValue::Enum(
                    Arc::from(owner),
                    Arc::from(field),
                    Arc::new(Vec::new()),
                )));
            }
        }
        Ok(None)
    }

    /// What `class.field` stands for where `site` is, decided once for the
    /// scope the code runs in.
    fn field_site(&self, site: &Expr, class: &str, field: &str) -> Arc<FieldSite> {
        let key = site as *const Expr as usize;
        let owner = self.macro_class_stack.last().map_or("", |owner| &**owner);
        if let Some(entry) = self.field_sites.borrow().get(&key)
            && Arc::ptr_eq(&entry.imports, &self.import_map)
            && entry.owner == owner
            && entry.class == class
            && entry.field == field
        {
            return Arc::clone(&entry.site);
        }
        let decided = Arc::new(self.decide_field_site(class, field));
        self.field_sites.borrow_mut().insert(
            key,
            FieldSiteEntry {
                imports: Arc::clone(&self.import_map),
                owner: owner.to_string(),
                class: class.to_string(),
                field: field.to_string(),
                site: Arc::clone(&decided),
            },
        );
        decided
    }

    fn decide_field_site(&self, class: &str, field: &str) -> FieldSite {
        if let Some(name) = self.runtime_class_name(&format!("{class}.{field}")) {
            return FieldSite::Class(name);
        }
        let owner = self.resolve_class_name(class);
        if owner == "Math" {
            return FieldSite::Unmemoized;
        }
        if let Some(slot) = self.static_slot(&owner, field) {
            return FieldSite::Static(slot);
        }
        if let Some((owner, 0)) = self
            .class_registry
            .as_ref()
            .and_then(|registry| registry.enum_constructor(Some(&owner), field))
        {
            return FieldSite::Constant(owner);
        }
        FieldSite::Value
    }

    /// Resolve declaration-local imports and typedef aliases before dispatch.
    /// The class `class_name` means where the running macro code is.
    ///
    /// The answer depends only on the import map, the class whose macro code
    /// runs and the registry, which does not change while this interpreter
    /// lives, so each is looked up once.
    fn resolve_class_name(&self, class_name: &str) -> String {
        let imports = Arc::as_ptr(&self.import_map) as usize;
        let owner = self.macro_class_stack.last().map_or("", |owner| &**owner);
        let known = self
            .resolved_class_names
            .borrow()
            .get(&imports)
            .and_then(|known| known.by_owner.get(owner)?.classes.get(class_name).cloned());
        if let Some(known) = known {
            return known;
        }
        let resolved = self.look_up_class_name(class_name);
        self.resolved_class_names
            .borrow_mut()
            .entry(imports)
            .or_insert_with(|| ResolvedNames {
                _imports: Arc::clone(&self.import_map),
                by_owner: Default::default(),
                extensions: Default::default(),
            })
            .by_owner
            .entry(owner.to_string())
            .or_default()
            .classes
            .insert(class_name.to_string(), resolved.clone());
        resolved
    }

    fn look_up_class_name(&self, class_name: &str) -> String {
        // `std.T` is the top-level `T`, whatever the module's scope shadows it with.
        if let Some(root) = class_name.strip_prefix("std.")
            && !self.import_map.contains_key("std")
        {
            return root.to_string();
        }
        let Some(registry) = &self.class_registry else {
            return self
                .import_map
                .get(class_name)
                .cloned()
                .unwrap_or_else(|| class_name.to_string());
        };
        let (head, tail) = class_name
            .split_once('.')
            .map_or((class_name, None), |(head, tail)| (head, Some(tail)));
        let imported = self.import_map.contains_key(head);
        let mut name = self
            .import_map
            .get(head)
            .map(|owner| tail.map_or_else(|| owner.clone(), |tail| format!("{owner}.{tail}")))
            .unwrap_or_else(|| class_name.into());
        // `Defs.Kind` names a type of the module `Defs` in the macro's own package.
        if name.contains('.')
            && !imported
            && registry.find_class(&name).is_none()
            && registry.find_alias(&name).is_none()
            && let Some(local) = self
                .macro_class_stack
                .last()
                .and_then(|owner| owner.rsplit_once('.'))
                .map(|(pack, _)| format!("{pack}.{name}"))
                .filter(|local| registry.has_type(local))
        {
            name = local;
        }
        // `import pack.Mod` and `using pack.Mod` bring in every type
        // `pack/Mod.hx` declares.
        if !name.contains('.')
            && !imported
            && let Some(found) = self
                .import_map
                .iter()
                .filter(|(key, _)| key.as_str() != WILDCARD_OWNERS_KEY)
                .flat_map(|(key, module)| {
                    if key == USING_OWNERS_KEY {
                        module.lines().collect::<Vec<_>>()
                    } else {
                        vec![module.as_str()]
                    }
                })
                .find_map(|module| {
                    let candidate = module
                        .rsplit_once('.')
                        .map_or_else(|| name.clone(), |(pack, _)| format!("{pack}.{name}"));
                    (registry.module_of(&candidate).as_deref() == Some(module)).then_some(candidate)
                })
        {
            name = found;
        }
        // A bare name is a module of the macro's own package before a global
        // type; a sub-type of another module is not visible by its name.
        if !name.contains('.')
            && !imported
            && let Some(local) = self
                .macro_class_stack
                .last()
                .and_then(|owner| owner.rsplit_once('.'))
                .map(|(pack, _)| format!("{pack}.{name}"))
                .filter(|local| registry.is_module_type(local))
        {
            name = local;
        }
        if !name.contains('.')
            && registry.find_class(&name).is_none()
            && registry.find_alias(&name).is_none()
        {
            let local = self
                .macro_class_stack
                .last()
                .and_then(|owner| owner.rsplit_once('.'))
                .map(|(pack, _)| format!("{pack}.{name}"));
            if let Some(local) = local.filter(|name| {
                registry.find_class(name).is_some() || registry.find_alias(name).is_some()
            }) {
                name = local;
            } else {
                for owner in self
                    .import_map
                    .get(WILDCARD_OWNERS_KEY)
                    .into_iter()
                    .flat_map(|owners| owners.split('\n'))
                {
                    let candidate = format!("{owner}.{name}");
                    if registry.find_class(&candidate).is_some()
                        || registry.find_alias(&candidate).is_some()
                    {
                        name = candidate;
                        break;
                    }
                }
            }
        }
        for _ in 0..64 {
            // Host implementations use the portable API across target-specific typedefs.
            if Self::intrinsic_class(&name) && registry.find_alias(&name).is_some() {
                return name;
            }
            if let Some(class) = registry.find_class(&name) {
                return class.qualified_name.clone();
            }
            let Some((parser::Type::Path { path, .. }, imports)) = registry.find_alias(&name)
            else {
                break;
            };
            let target = if path.package.is_empty() {
                imports
                    .get(&path.name)
                    .cloned()
                    .unwrap_or_else(|| path.name.clone())
            } else {
                path.package
                    .iter()
                    .chain(std::iter::once(&path.name))
                    .chain(path.sub.iter())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(".")
            };
            if target == name {
                break;
            }
            name = target;
        }
        name
    }

    fn runtime_class_name(&self, name: &str) -> Option<String> {
        let resolved = self.resolve_class_name(name);
        if Self::intrinsic_class(&resolved) {
            return Some(resolved);
        }
        if let Some(known) = self.runtime_names.borrow().get(&resolved) {
            return known.clone();
        }
        let found = self
            .class_registry
            .as_ref()?
            .runtime_class_name(&resolved)
            .map(str::to_string);
        self.runtime_names
            .borrow_mut()
            .insert(resolved, found.clone());
        found
    }

    fn intrinsic_class(name: &str) -> bool {
        matches!(
            name,
            "String"
                | "Int"
                | "Float"
                | "Bool"
                | "Array"
                | "Dynamic"
                | "Std"
                | "Reflect"
                | "Type"
                | "Math"
                | "StringTools"
                | "Lambda"
                | "Sys"
                | "StringBuf"
                | "EReg"
                | "haxe.io.Bytes"
                | "haxe.Json"
                | "haxe.crypto.Md5"
                | "haxe.crypto.Sha1"
                | "haxe.crypto.Sha224"
                | "haxe.crypto.Sha256"
                | "haxe.crypto.Base64"
                | "haxe.crypto.Crc32"
                | "haxe.crypto.Adler32"
                | "haxe.format.JsonPrinter"
                | "Date"
                | "sys.io.File"
                | "sys.io.Process"
                | "sys.FileSystem"
                | "haxe.macro.Context"
                | "haxe.macro.Compiler"
                | "haxe.macro.ExprTools"
                | "haxe.macro.TypeTools"
                | "haxe.macro.ComplexTypeTools"
        )
    }

    /// Whether `base` names a user enum, which a haxe.macro enum of the same
    /// simple name (`Type`, `Constant`) does not shadow.
    fn names_user_enum(&self, base: &Expr) -> bool {
        let Some(registry) = self.class_registry.as_ref() else {
            return false;
        };
        let Some((path, _)) = extract_qualified_call(base, "") else {
            return false;
        };
        if self
            .env
            .get(path.split('.').next().unwrap_or_default())
            .is_some()
        {
            return false;
        }
        let owner = self.resolve_class_name(&path);
        !owner.starts_with("haxe.macro.") && registry.enum_constructor_names(&owner).is_some()
    }

    /// The modules an `import` or `using` of this scope names.
    fn imported_modules(&self) -> Vec<String> {
        self.import_map
            .iter()
            .filter(|(key, _)| key.as_str() != WILDCARD_OWNERS_KEY)
            .flat_map(|(key, path)| {
                if key == USING_OWNERS_KEY {
                    path.lines().map(str::to_string).collect::<Vec<_>>()
                } else {
                    vec![path.clone()]
                }
            })
            .collect()
    }

    /// A constructor name several enums in scope declare: the one whose
    /// declared parameter types the arguments fit, when exactly one does.
    fn constructor_by_arguments(&self, name: &str, args: &[MacroValue]) -> Option<String> {
        let registry = self.class_registry.as_ref()?;
        let mut modules = self.imported_modules();
        if let Some(module) = self
            .macro_class_stack
            .last()
            .and_then(|owner| registry.module_of(owner))
        {
            modules.push(module);
        }
        let candidates: std::collections::BTreeMap<_, _> = modules
            .iter()
            .flat_map(|module| registry.enum_constructors_in_module(module, name))
            .collect();
        let mut fitting = candidates.into_iter().filter(|(_, params)| {
            params.len() == args.len()
                && params.iter().zip(args).all(|(ty, arg)| {
                    ty.as_ref()
                        .is_none_or(|ty| self.value_matches_type(arg, ty))
                })
        });
        let (owner, _) = fitting.next()?;
        fitting.next().is_none().then_some(owner)
    }

    /// The enum abstract whose constant `name` is, when that abstract is in
    /// scope here: declared by the running module, or imported itself, by
    /// its module, or by a wildcard over its package.
    fn visible_enum_constant(&self, name: &str) -> Option<String> {
        let registry = self.class_registry.as_ref()?;
        let owner = registry.enum_constant_owner(name)?;
        let module = registry.module_of(&owner);
        let package = owner.rsplit_once('.').map(|(package, _)| package);
        let running = self
            .macro_class_stack
            .last()
            .and_then(|class| registry.module_of(class));
        let imported = self
            .import_map
            .iter()
            .any(|(key, path)| match key.as_str() {
                WILDCARD_OWNERS_KEY => path
                    .lines()
                    .any(|wildcard| Some(wildcard) == package || wildcard == owner),
                USING_OWNERS_KEY => false,
                _ => path == &owner || Some(path) == module.as_ref(),
            });
        (imported || (module.is_some() && module == running)).then_some(owner)
    }

    /// `TAnonymous`, which both `ComplexType` and `haxe.macro.Type` declare, is
    /// `ComplexType`'s unless qualified as `Type` or `haxe.macro.Type` is imported.
    fn names_complex_type(&self, qualifier: Option<&str>, name: &str) -> bool {
        if enum_ctor_tag(name).is_none() {
            return false;
        }
        match qualifier {
            Some(path) => !matches!(path.rsplit('.').next(), Some("Type")),
            None => self.import_map.get("Type").map(String::as_str) != Some("haxe.macro.Type"),
        }
    }

    /// An enum constructor in scope that is not a haxe.macro one.
    /// `x == Ctor`: a bare constructor name takes its enum from the value it
    /// is compared with, before any enum in scope.
    fn hinted_constructor(&self, hint: &MacroValue, expr: &Expr) -> Option<MacroValue> {
        let ExprKind::Ident(name) = &expr.kind else {
            return None;
        };
        self.hinted_named(hint, name)
    }

    fn hinted_named(&self, hint: &MacroValue, name: &str) -> Option<MacroValue> {
        if self.env.get(name).is_some() {
            return None;
        }
        let MacroValue::Enum(owner, ..) = hint.underlying() else {
            return None;
        };
        let (owner, arity) = self
            .class_registry
            .as_ref()?
            .enum_constructor(Some(&**owner), name)?;
        (arity == 0)
            .then(|| MacroValue::Enum(Arc::from(owner), Arc::from(name), Arc::new(Vec::new())))
    }

    /// `var x:E = Ctor(...)`: a bare constructor in result position belongs
    /// to the declared enum, whatever else is in scope.
    fn eval_typed_init(
        &mut self,
        init: &Expr,
        ty: Option<&parser::Type>,
    ) -> Result<MacroValue, MacroError> {
        let Some(parser::Type::Path { path, .. }) = ty else {
            return self.eval_value(init);
        };
        let owner = self.type_name_path(path);
        let mut sites = Vec::new();
        result_constructor_sites(init, &mut sites);
        // A site already claimed belongs to an outer evaluation of the same node.
        sites.retain(|&site| self.expected_enums.insert(site, owner.clone()).is_none());
        let result = self.eval_value(init);
        for site in sites {
            self.expected_enums.remove(&site);
        }
        result
    }

    /// The declared enum's constructor `name`, when `site` is in result
    /// position of a typed initialiser.
    /// A haxe.macro enum is left to the haxe.macro constructors, which build
    /// the shape reification reads.
    fn expected_constructor(&self, site: &Expr, name: &str) -> Option<(String, usize)> {
        if self.expected_enums.is_empty() {
            return None;
        }
        let owner = self.expected_enums.get(&(site as *const Expr as usize))?;
        if owner.starts_with("haxe.macro.") {
            return None;
        }
        self.class_registry
            .as_ref()?
            .enum_constructor(Some(owner), name)
    }

    /// `site` is in result position of an initialiser typed as a haxe.macro enum.
    fn expects_macro_enum(&self, site: &Expr) -> bool {
        self.expected_enums
            .get(&(site as *const Expr as usize))
            .is_some_and(|owner| owner.starts_with("haxe.macro."))
    }

    /// `import a.B.f` or `import a.B.f in g`: the class and static `name` stands for.
    fn static_field_import(&self, name: &str) -> Option<(String, String)> {
        let (owner, member) = self.import_map.get(name)?.rsplit_once('.')?;
        self.class_registry
            .as_ref()?
            .find_executable_class(owner)
            .map(|_| (owner.to_string(), member.to_string()))
    }

    fn user_enum_constructor(&self, name: &str) -> Option<(String, usize)> {
        self.scoped_enum_constructor(name)
            .filter(|(owner, _)| !owner.starts_with("haxe.macro."))
    }

    fn scoped_enum_constructor(&self, name: &str) -> Option<(String, usize)> {
        let imports = Arc::as_ptr(&self.import_map) as usize;
        let owner = self.macro_class_stack.last().map_or("", |owner| &**owner);
        if let Some(known) = self
            .resolved_class_names
            .borrow()
            .get(&imports)
            .and_then(|known| known.by_owner.get(owner)?.constructors.get(name))
        {
            return known.clone();
        }
        let found = self.look_up_scoped_enum_constructor(name);
        self.resolved_class_names
            .borrow_mut()
            .entry(imports)
            .or_insert_with(|| ResolvedNames {
                _imports: Arc::clone(&self.import_map),
                by_owner: Default::default(),
                extensions: Default::default(),
            })
            .by_owner
            .entry(owner.to_string())
            .or_default()
            .constructors
            .insert(name.to_string(), found.clone());
        found
    }

    fn look_up_scoped_enum_constructor(&self, name: &str) -> Option<(String, usize)> {
        let registry = self.class_registry.as_ref()?;
        if let Some((owner, constructor)) = self
            .import_map
            .get(name)
            .and_then(|path| path.rsplit_once('.'))
            && constructor == name
            && let Some(found) = registry.enum_constructor(Some(owner), name)
        {
            return Some(found);
        }
        // The running module's own enums, private ones included, then the
        // enums of the modules it imports.
        if let Some(module) = self
            .macro_class_stack
            .last()
            .and_then(|owner| registry.module_of(owner))
            && let Some(found) = registry.enum_constructor_in_module(&module, name)
        {
            return Some(found);
        }
        let candidates: std::collections::BTreeSet<_> = self
            .imported_modules()
            .into_iter()
            .filter_map(|owner| {
                registry
                    .enum_constructor(Some(&owner), name)
                    .or_else(|| registry.enum_constructor_in_module(&owner, name))
                    // The enums a module's typedefs name come in with its types,
                    // through however many typedefs lie between.
                    .or_else(|| {
                        registry.using_members(&owner)?.iter().find_map(|member| {
                            registry.enum_constructor(Some(&self.resolve_class_name(member)), name)
                        })
                    })
            })
            .collect();
        if candidates.len() == 1 {
            return candidates.into_iter().next();
        }
        if let Some((package, _)) = self
            .macro_class_stack
            .last()
            .and_then(|owner| owner.rsplit_once('.'))
            && let Some(found) = registry.enum_constructor_in_scope(package, name)
        {
            return Some(found);
        }
        let wildcards: std::collections::BTreeSet<_> = self
            .import_map
            .get(WILDCARD_OWNERS_KEY)
            .into_iter()
            .flat_map(|owners| owners.lines())
            .filter_map(|owner| registry.enum_constructor_in_scope(owner, name))
            .collect();
        if wildcards.len() == 1 {
            return wildcards.into_iter().next();
        }
        registry.enum_constructor(None, name)
    }

    fn is_of_type(&self, value: &MacroValue, expected: &MacroValue) -> bool {
        let MacroValue::Class(name) = expected else {
            return false;
        };
        if matches!(value, MacroValue::Null) {
            return false;
        }
        match (value, name.as_ref()) {
            (_, "Dynamic") => true,
            (MacroValue::Bool(_), "Bool")
            | (MacroValue::String(_), "String")
            | (MacroValue::Array(_), "Array") => true,
            (MacroValue::Int(value), "Int") => i32::try_from(*value).is_ok(),
            (MacroValue::Float(value), "Int") => {
                value.fract() == 0.0 && *value >= i32::MIN as f64 && *value <= i32::MAX as f64
            }
            (MacroValue::Int(_) | MacroValue::Float(_), "Float") => true,
            (MacroValue::Object(fields), _) => fields
                .read()
                .get("__type__")
                .and_then(MacroValue::as_string)
                .is_some_and(|actual| {
                    actual == name.as_ref()
                        || self
                            .class_registry
                            .as_ref()
                            .is_some_and(|classes| classes.is_subclass(actual, name))
                }),
            _ => false,
        }
    }

    /// Try to dispatch a static class method call (e.g., Context.parse, Std.string)
    /// `E.createAll()` and the other tools of `haxe.EnumTools`, which every
    /// module is `using`: the `Type` function each tool forwards to, `E` first.
    fn enum_tools_call(
        &mut self,
        owner: &str,
        method: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        let forward = match method {
            "createAll" => "allEnums",
            "createByName" => "createEnum",
            "createByIndex" => "createEnumIndex",
            "getConstructors" => "getEnumConstructs",
            "getName" => "getEnumName",
            _ => return Ok(None),
        };
        let resolved = self.resolve_class_name(owner);
        let is_enum = self
            .class_registry
            .as_ref()
            .is_some_and(|registry| registry.enum_constructor_names(&resolved).is_some());
        if !is_enum {
            return Ok(None);
        }
        let mut forwarded = vec![MacroValue::Class(Arc::from(owner))];
        forwarded.extend(args.iter().cloned());
        self.try_static_call("std.Type", forward, &forwarded, location)
    }

    fn try_static_call(
        &mut self,
        class_name: &str,
        method: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        let owner = self.resolve_class_name(class_name);
        if let Some(signature) = self
            .class_registry
            .as_ref()
            .and_then(|registry| registry.method_signature(&owner, method))
            .filter(|signature| signature.is_static)
        {
            let params = &signature.function.params;
            let required = params
                .iter()
                .filter(|param| !param.optional && !param.rest && param.default_value.is_none())
                .count();
            if args.len() < required
                || (!params.iter().any(|param| param.rest) && args.len() > params.len())
            {
                return Err(MacroError::TypeError {
                    message: format!(
                        "{owner}.{method} expects {required}..{} arguments, found {}",
                        params.len(),
                        args.len()
                    ),
                    location,
                });
            }
        }
        match self.try_intrinsic_static_call(class_name, method, args, location)? {
            Some(value) => Ok(Some(value)),
            None => {
                let owner = self.resolve_class_name(class_name);
                if let Some((owner, arity)) = self
                    .class_registry
                    .as_ref()
                    .and_then(|registry| registry.enum_constructor(Some(&owner), method))
                    && args.len() <= arity
                {
                    return self
                        .enum_value(&owner, method, args.to_vec(), location)
                        .map(Some);
                }
                self.try_registered_static_call(class_name, method, args, location)
            }
        }
    }

    fn try_intrinsic_static_call(
        &mut self,
        class_name: &str,
        method: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        let unwrapped: Vec<_> = args
            .iter()
            .map(|value| value.underlying().clone())
            .collect();
        let args = unwrapped.as_slice();
        // Resolve bare class names through imports
        let resolved = self.resolve_class_name(class_name);
        if super::parallel::in_speculation() {
            if resolved == "haxe.macro.Context"
                && method == "makePosition"
                && let Some(info) = args.first()
                && let Some(position) = super::transaction::make_position(info)
            {
                return Ok(Some(position));
            }
            if super::transaction::defer_host(&resolved, method, args) {
                return Ok(Some(MacroValue::Null));
            }
            if super::transaction::reads_files(&resolved, method) {
                super::transaction::note_file_read();
            } else if super::parallel::forbids(&resolved, method) {
                super::parallel::abort();
                return Err(MacroError::TimeBudgetExceeded { location });
            }
        } else if super::transaction::running()
            && super::transaction::writes_files(&resolved, method)
        {
            super::transaction::note_file_write();
        }
        if method == "parse"
            && matches!(resolved.as_str(), "Xml" | "haxe.xml.Parser")
            && let [MacroValue::String(text)] | [MacroValue::String(text), MacroValue::Bool(false)] =
                args
            && let Some(document) = self.parse_xml_natively(text, location)?
        {
            return Ok(Some(document));
        }
        // An expression macro's local class is the one its call sits in; a
        // build macro's context names the class being built instead.
        let built = self
            .macro_context
            .as_ref()
            .and_then(|ctx| ctx.build_class.as_ref())
            .map(|build| build.qualified_name.as_str());
        if resolved == "haxe.macro.Context"
            && method == "getLocalClass"
            && let Some(view) = built.or(self.local_class.as_deref()).and_then(|name| {
                self.class_registry
                    .as_ref()?
                    .local_class_view(name, built.is_some())
            })
        {
            return Ok(Some(view));
        }
        if resolved == "haxe.io.Path"
            && let Some(value) = host_path::call(method, args)
        {
            return Ok(Some(value));
        }
        if let Some(value) = self.host_std_static(&resolved, method, args, location)? {
            return Ok(Some(value));
        }
        match resolved.as_str() {
            "haxe.macro.Compiler" => match method {
                "addGlobalMetadata" => {
                    self.global_metadata
                        .push(super::compiler_api::GlobalMetadata::from_args(
                            args, location,
                        )?);
                    Ok(Some(MacroValue::Null))
                }
                "define" => {
                    let name = args
                        .first()
                        .map(MacroValue::to_display_string)
                        .unwrap_or_default();
                    let value = args
                        .get(1)
                        .filter(|v| !matches!(v, MacroValue::Null))
                        .map(MacroValue::to_display_string)
                        .unwrap_or_else(|| "1".into());
                    self.compiler_defines.insert(name.clone(), value.clone());
                    if let Some(ctx) = &mut self.macro_context {
                        ctx.defines.insert(name.replace('-', "_"), value.clone());
                        ctx.defines.insert(name, value);
                    }
                    Ok(Some(MacroValue::Null))
                }
                "getDisplayPos" => Ok(Some(super::context_api::display_pos_value())),
                _ => Err(MacroError::ContextError {
                    method: format!("Compiler.{method}"),
                    message: format!("unsupported Compiler method: {method}"),
                    location,
                }),
            },
            "haxe.macro.Context" if method == "getLocalImports" => {
                Ok(Some(local_imports_value(&self.local_imports)))
            }
            // `withImports(imports, usings, f)`: `f`'s result, with the imports
            // and usings in scope of whatever `f` types.
            "haxe.macro.Context" if method == "withImports" => {
                let strings = |v: Option<&MacroValue>| -> Vec<String> {
                    match v {
                        Some(MacroValue::Array(items)) => {
                            items.read().iter().map(|i| i.to_display_string()).collect()
                        }
                        _ => Vec::new(),
                    }
                };
                let (imports, usings) = (strings(args.first()), strings(args.get(1)));
                let token = self
                    .ctx_mut()
                    .and_then(|ctx| ctx.enter_imports(&imports, &usings));
                let f = args.get(2).cloned().unwrap_or(MacroValue::Null);
                let result = self.call_value(f, Vec::new(), location);
                if let (Some(token), Some(ctx)) = (token, self.ctx_mut()) {
                    ctx.exit_imports(token);
                }
                result.map(Some)
            }
            // An expression macro's expected type is known only to the typer,
            // so the call defers until lowering reaches its site.
            "haxe.macro.Context"
                if method == "getExpectedType" && self.is_untyped_expression_macro() =>
            {
                Err(MacroError::NeedsTyper { location })
            }
            "haxe.macro.Context" => {
                // Use the stored macro_context if available (set by @:build
                // pipeline so Context.getBuildFields() returns class fields).
                // Fall back to a fresh empty context for expression macros.
                let mut fresh = self
                    .class_registry
                    .as_ref()
                    .map(|classes| classes.macro_context())
                    .unwrap_or_default();
                let ctx = self.macro_context.as_mut().unwrap_or(&mut fresh);
                let pending = (method == "getType")
                    .then(|| {
                        let name = args.first()?.as_string()?;
                        self.defined_types
                            .iter()
                            .find(|definition| definition.qualified_name() == name)
                    })
                    .flatten();
                let result = match pending {
                    Some(definition) => ctx.get_defined_type(definition, location),
                    None => ctx.dispatch(method, args, location),
                }?;
                self.defined_types.extend(ctx.take_defined_types());
                self.hooks.extend(ctx.take_hooks());
                Ok(Some(result))
            }
            "String" if method == "fromCharCode" => {
                let character = args
                    .first()
                    .and_then(MacroValue::as_int)
                    .and_then(|code| u32::try_from(code).ok())
                    .and_then(char::from_u32);
                Ok(Some(MacroValue::String(Arc::from(
                    character.map_or_else(String::new, |character| character.to_string()),
                ))))
            }
            "Std" => match method {
                "isOfType" | "is" => Ok(Some(MacroValue::Bool(self.is_of_type(
                    args.first().unwrap_or(&MacroValue::Null),
                    args.get(1).unwrap_or(&MacroValue::Null),
                )))),
                "string" => {
                    let val = args.first().unwrap_or(&MacroValue::Null);
                    if let MacroValue::Object(obj) = val
                        && obj.read().get("__type__").and_then(MacroValue::as_string)
                            == Some("StringBuf")
                    {
                        return Ok(Some(
                            obj.read()
                                .get("__data__")
                                .cloned()
                                .unwrap_or(MacroValue::Null),
                        ));
                    }
                    // A Type's rendering needs the live typer during re-expansion.
                    if let MacroValue::Type(id) = val {
                        if let Some(rendered) =
                            self.ctx_mut().and_then(|ctx| ctx.format_type(*id, true))
                        {
                            return Ok(Some(MacroValue::String(Arc::from(rendered.as_str()))));
                        }
                    }
                    Ok(Some(MacroValue::String(Arc::from(
                        val.to_display_string().as_str(),
                    ))))
                }
                "int" | "parseInt" => {
                    let val = args.first().unwrap_or(&MacroValue::Null);
                    match val {
                        MacroValue::String(s) => {
                            let n = s.parse::<i64>().unwrap_or(0);
                            Ok(Some(MacroValue::Int(n)))
                        }
                        MacroValue::Int(n) => Ok(Some(MacroValue::Int(*n))),
                        MacroValue::Float(f) => Ok(Some(MacroValue::Int(*f as i64))),
                        _ => Ok(Some(MacroValue::Int(0))),
                    }
                }
                "parseFloat" => {
                    let val = args.first().unwrap_or(&MacroValue::Null);
                    match val {
                        MacroValue::String(s) => {
                            let f = s.parse::<f64>().unwrap_or(0.0);
                            Ok(Some(MacroValue::Float(f)))
                        }
                        MacroValue::Float(f) => Ok(Some(MacroValue::Float(*f))),
                        MacroValue::Int(n) => Ok(Some(MacroValue::Float(*n as f64))),
                        _ => Ok(Some(MacroValue::Float(0.0))),
                    }
                }
                _ => Ok(None),
            },
            "Math" => match method {
                "isNaN" | "isFinite" => {
                    let value = args
                        .first()
                        .and_then(MacroValue::as_float)
                        .unwrap_or(f64::NAN);
                    Ok(Some(MacroValue::Bool(if method == "isNaN" {
                        value.is_nan()
                    } else {
                        value.is_finite()
                    })))
                }
                "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sqrt" | "exp" | "log"
                | "fround" | "ffloor" | "fceil" => {
                    let value = args
                        .first()
                        .and_then(MacroValue::as_float)
                        .unwrap_or(f64::NAN);
                    let result = match method {
                        "sin" => value.sin(),
                        "cos" => value.cos(),
                        "tan" => value.tan(),
                        "asin" => value.asin(),
                        "acos" => value.acos(),
                        "atan" => value.atan(),
                        "sqrt" => value.sqrt(),
                        "exp" => value.exp(),
                        "log" => value.ln(),
                        "ffloor" => value.floor(),
                        "fceil" => value.ceil(),
                        _ => (value + 0.5).floor(),
                    };
                    Ok(Some(MacroValue::Float(result)))
                }
                "atan2" | "pow" => {
                    let a = args
                        .first()
                        .and_then(MacroValue::as_float)
                        .unwrap_or(f64::NAN);
                    let b = args
                        .get(1)
                        .and_then(MacroValue::as_float)
                        .unwrap_or(f64::NAN);
                    Ok(Some(MacroValue::Float(if method == "pow" {
                        a.powf(b)
                    } else {
                        a.atan2(b)
                    })))
                }
                "round" => Ok(Some(MacroValue::Int(
                    (args.first().and_then(MacroValue::as_float).unwrap_or(0.0) + 0.5).floor()
                        as i64,
                ))),
                "abs" => {
                    let val = args.first().unwrap_or(&MacroValue::Null);
                    match val {
                        MacroValue::Int(n) => Ok(Some(MacroValue::Int(n.abs()))),
                        MacroValue::Float(f) => Ok(Some(MacroValue::Float(f.abs()))),
                        _ => Ok(None),
                    }
                }
                "floor" => {
                    let val = args.first().unwrap_or(&MacroValue::Null);
                    match val {
                        MacroValue::Float(f) => Ok(Some(MacroValue::Int(f.floor() as i64))),
                        MacroValue::Int(n) => Ok(Some(MacroValue::Int(*n))),
                        _ => Ok(None),
                    }
                }
                "ceil" => {
                    let val = args.first().unwrap_or(&MacroValue::Null);
                    match val {
                        MacroValue::Float(f) => Ok(Some(MacroValue::Int(f.ceil() as i64))),
                        MacroValue::Int(n) => Ok(Some(MacroValue::Int(*n))),
                        _ => Ok(None),
                    }
                }
                "max" => {
                    let a = args.first().and_then(|v| v.as_float()).unwrap_or(0.0);
                    let b = args.get(1).and_then(|v| v.as_float()).unwrap_or(0.0);
                    Ok(Some(MacroValue::Float(a.max(b))))
                }
                "min" => {
                    let a = args.first().and_then(|v| v.as_float()).unwrap_or(0.0);
                    let b = args.get(1).and_then(|v| v.as_float()).unwrap_or(0.0);
                    Ok(Some(MacroValue::Float(a.min(b))))
                }
                _ => Ok(None),
            },
            "sys.FileSystem" => {
                if matches!(
                    method,
                    "exists" | "isDirectory" | "fullPath" | "readDirectory" | "stat"
                ) && let Some(path) = args.first().and_then(MacroValue::as_string)
                    && let Some(dependencies) = self.dependencies()
                {
                    dependencies.register_read(path);
                }
                let result = super::filesystem::call(method, args, location)?;
                if matches!(
                    method,
                    "createDirectory" | "deleteFile" | "deleteDirectory" | "rename"
                ) && let Some(dependencies) = self.dependencies()
                {
                    for path in args.iter().filter_map(MacroValue::as_string) {
                        dependencies.refresh_written(path);
                    }
                }
                Ok(result)
            }
            "haxe.Json" if method == "parse" => {
                let text = args
                    .first()
                    .and_then(MacroValue::as_string)
                    .ok_or_else(|| MacroError::TypeError {
                        message: "Json.parse expects a string".into(),
                        location,
                    })?;
                let value =
                    serde_json::from_str(text).map_err(|error| MacroError::RuntimeError {
                        message: format!("Json.parse failed: {error}"),
                        location,
                    })?;
                Ok(Some(super::assets::json_value(value)))
            }
            "haxe.crypto.Md5" if method == "encode" => {
                let value = args
                    .first()
                    .and_then(MacroValue::as_string)
                    .ok_or_else(|| MacroError::TypeError {
                        message: "Md5.encode expects a string".into(),
                        location,
                    })?;
                Ok(Some(MacroValue::from_string(super::assets::md5(
                    value.as_bytes(),
                ))))
            }
            "haxe.crypto.Md5" if method == "make" => {
                use md5::{Digest, Md5};
                let bytes = args
                    .first()
                    .and_then(super::assets::bytes_data)
                    .ok_or_else(|| MacroError::TypeError {
                        message: "Md5.make expects Bytes".into(),
                        location,
                    })?;
                Ok(Some(super::assets::bytes_value(
                    Md5::digest(&bytes).to_vec(),
                )))
            }
            "haxe.io.Bytes" if method == "ofString" => {
                if args.get(1).is_some_and(|encoding| !matches!(encoding, MacroValue::Null) && !matches!(encoding, MacroValue::Enum(_, name, _) if name.as_ref() == "UTF8")) {
                    return Err(MacroError::UnsupportedOperation { operation: "Bytes.ofString with non-UTF8 encoding".into(), location });
                }
                let value = args
                    .first()
                    .and_then(MacroValue::as_string)
                    .ok_or_else(|| MacroError::TypeError {
                        message: "Bytes.ofString expects a string".into(),
                        location,
                    })?;
                Ok(Some(super::assets::bytes_value(value.as_bytes().to_vec())))
            }
            "sys.io.File" => match method {
                "getBytes" => {
                    let path = args
                        .first()
                        .and_then(MacroValue::as_string)
                        .ok_or_else(|| MacroError::TypeError {
                            message: "File.getBytes expects a path string".into(),
                            location,
                        })?;
                    if let Some(dependencies) = self.dependencies() {
                        dependencies.register_read(path);
                    }
                    let bytes = std::fs::read(path).map_err(|error| MacroError::RuntimeError {
                        message: format!("File.getBytes('{path}') failed: {error}"),
                        location,
                    })?;
                    if let Some(dependencies) = self.dependencies() {
                        dependencies.register_content(path, &bytes);
                    }
                    Ok(Some(super::assets::bytes_value(bytes)))
                }
                "getContent" => {
                    let path = args.first().map(|v| value_to_string(v)).unwrap_or_default();
                    if let Some(dependencies) = self.dependencies() {
                        dependencies.register_read(&path);
                    }
                    match std::fs::read_to_string(&path) {
                        Ok(content) => {
                            if let Some(dependencies) = self.dependencies() {
                                dependencies.register_content(&path, content.as_bytes());
                            }
                            Ok(Some(MacroValue::String(Arc::from(content.as_str()))))
                        }
                        Err(e) => Err(MacroError::RuntimeError {
                            message: format!("File.getContent('{}') failed: {}", path, e),
                            location,
                        }),
                    }
                }
                "saveContent" => {
                    super::budget::require_effects(location)?;
                    let path = args.first().map(|v| value_to_string(v)).unwrap_or_default();
                    let content = args.get(1).map(|v| value_to_string(v)).unwrap_or_default();
                    std::fs::write(&path, &content).map_err(|e| MacroError::RuntimeError {
                        message: format!("File.saveContent('{}') failed: {}", path, e),
                        location,
                    })?;
                    if let Some(dependencies) = self.dependencies() {
                        dependencies.refresh_written(&path);
                    }
                    Ok(Some(MacroValue::Null))
                }
                _ => Ok(None),
            },
            "Sys" | "sys.Sys" => self.system_call(method, args, location),
            "Reflect" => {
                let target = args.first().cloned().unwrap_or(MacroValue::Null);
                let name = args
                    .get(1)
                    .and_then(|v| v.as_string())
                    .unwrap_or("")
                    .to_string();
                let object = match &target {
                    MacroValue::Object(map) => Some(map.clone()),
                    _ => None,
                };
                Ok(Some(match method {
                    "field" | "getProperty" => object
                        .and_then(|m| m.read().get(&name).cloned())
                        .unwrap_or(MacroValue::Null),
                    "hasField" => {
                        MacroValue::Bool(object.is_some_and(|m| m.read().contains_key(&name)))
                    }
                    "fields" => MacroValue::array(
                        object
                            .map(|m| {
                                m.read()
                                    .visible()
                                    .map(|(k, _)| MacroValue::String(Arc::from(k.as_str())))
                                    .collect()
                            })
                            .unwrap_or_default(),
                    ),
                    "setField" | "setProperty" => {
                        let value = args.get(2).cloned().unwrap_or(MacroValue::Null);
                        if let Some(object) = object {
                            object.write(|fields| fields.insert(name, value));
                        }
                        MacroValue::Null
                    }
                    "deleteField" => MacroValue::Bool(object.is_some_and(|object| {
                        object.write(|fields| fields.remove(&name)).is_some()
                    })),
                    "isObject" => MacroValue::Bool(matches!(
                        target,
                        MacroValue::Object(_) | MacroValue::String(_) | MacroValue::Array(_)
                    )),
                    "isFunction" => MacroValue::Bool(matches!(target, MacroValue::Function(_))),
                    "isEnumValue" => MacroValue::Bool(matches!(target, MacroValue::Enum(..))),
                    "copy" => match &target {
                        MacroValue::Object(fields) => MacroValue::Object(fields.copy()),
                        _ => target,
                    },
                    "compare" => {
                        let other = args.get(1).cloned().unwrap_or(MacroValue::Null);
                        let ordering = match (&target, &other) {
                            (MacroValue::Int(a), MacroValue::Int(b)) => a.cmp(b) as i64,
                            (MacroValue::String(a), MacroValue::String(b)) => a.cmp(b) as i64,
                            _ => 0,
                        };
                        MacroValue::Int(ordering)
                    }
                    "callMethod" => {
                        let func = args.get(1).cloned().unwrap_or(MacroValue::Null);
                        let call_args = match args.get(2) {
                            Some(MacroValue::Array(a)) => a.read().as_ref().clone(),
                            _ => Vec::new(),
                        };
                        return self.call_value(func, call_args, location).map(Some);
                    }
                    _ => return Ok(None),
                }))
            }
            "Type" => {
                let target = args.first().cloned().unwrap_or(MacroValue::Null);
                Ok(Some(match method {
                    // Classes are named by their dotted path.
                    "getClass" => match &target {
                        MacroValue::Position(_) => {
                            MacroValue::String(Arc::from("haxe.macro.Position"))
                        }
                        MacroValue::String(_) => MacroValue::String(Arc::from("String")),
                        MacroValue::Array(_) => MacroValue::String(Arc::from("Array")),
                        _ => MacroValue::Null,
                    },
                    "getClassName" | "getEnumName" => match &target {
                        MacroValue::String(_) => target.clone(),
                        _ => MacroValue::Null,
                    },
                    "getInstanceFields" => {
                        let names: &[&str] = match target.as_string() {
                            Some("haxe.macro.Position") => &["file", "min", "max"],
                            _ => &[],
                        };
                        MacroValue::array(
                            names
                                .iter()
                                .map(|n| MacroValue::String(Arc::from(*n)))
                                .collect(),
                        )
                    }
                    "enumConstructor" => match &target {
                        MacroValue::Enum(_, variant, _) => MacroValue::String(variant.clone()),
                        _ => object_enum_constructor(&target)
                            .map_or(MacroValue::Null, |(_, tag)| {
                                MacroValue::String(Arc::from(tag))
                            }),
                    },
                    "enumParameters" => match &target {
                        MacroValue::Enum(_, _, payload) => MacroValue::array(payload.to_vec()),
                        _ => MacroValue::array(object_enum_parameters(&target)),
                    },
                    "enumEq" => MacroValue::Bool(Some(&target) == args.get(1)),
                    _ => return Ok(None),
                }))
            }
            "StringTools" | "haxe.StringTools" => match method {
                "fastCodeAt" | "unsafeCodeAt" => {
                    let text = args.first().and_then(|value| match value {
                        MacroValue::String(text) => Some(text),
                        _ => None,
                    });
                    let index = args.get(1).and_then(MacroValue::as_int).unwrap_or(0);
                    let code = usize::try_from(index)
                        .ok()
                        .and_then(|index| text.and_then(|text| self.characters.at(text, index)));
                    Ok(Some(MacroValue::Int(
                        code.map_or(-1, |character| character as i64),
                    )))
                }
                "isEof" => Ok(Some(MacroValue::Bool(
                    args.first().and_then(MacroValue::as_int) == Some(-1),
                ))),
                "htmlEscape" => {
                    let text = args.first().and_then(|v| v.as_string()).unwrap_or("");
                    let quotes = matches!(args.get(1), Some(MacroValue::Bool(true)));
                    let mut escaped = String::with_capacity(text.len());
                    for character in text.chars() {
                        match character {
                            '&' => escaped.push_str("&amp;"),
                            '<' => escaped.push_str("&lt;"),
                            '>' => escaped.push_str("&gt;"),
                            '"' if quotes => escaped.push_str("&quot;"),
                            '\'' if quotes => escaped.push_str("&#039;"),
                            other => escaped.push(other),
                        }
                    }
                    Ok(Some(MacroValue::String(Arc::from(escaped))))
                }
                "trim" => {
                    let s = args.first().and_then(|v| v.as_string()).unwrap_or("");
                    Ok(Some(MacroValue::String(Arc::from(s.trim()))))
                }
                "replace" => {
                    let s = args
                        .first()
                        .and_then(|v| v.as_string())
                        .unwrap_or("")
                        .to_string();
                    let from = args.get(1).and_then(|v| v.as_string()).unwrap_or("");
                    let to = args.get(2).and_then(|v| v.as_string()).unwrap_or("");
                    Ok(Some(MacroValue::String(Arc::from(
                        s.replace(from, to).as_str(),
                    ))))
                }
                "startsWith" | "endsWith" | "contains" => {
                    let s = args.first().and_then(|v| v.as_string()).unwrap_or("");
                    let part = args.get(1).and_then(|v| v.as_string()).unwrap_or("");
                    Ok(Some(MacroValue::Bool(match method {
                        "startsWith" => s.starts_with(part),
                        "endsWith" => s.ends_with(part),
                        _ => s.contains(part),
                    })))
                }
                _ => Ok(None),
            },
            "haxe.macro.MacroStringTools" | "MacroStringTools" if method == "isFormatExpr" => {
                let definition = args
                    .first()
                    .map(|value| self.field_access(value, "expr", location))
                    .transpose()?;
                let formatted = matches!(definition,
                    Some(MacroValue::Enum(_, constructor, arguments))
                    if &*constructor == "EConst"
                        && matches!(arguments.first(), Some(MacroValue::Enum(_, constant, values))
                            if &**constant == "CString"
                                && matches!(values.get(1), Some(MacroValue::Enum(_, quotes, _))
                                    if &**quotes == "SingleQuotes")));
                Ok(Some(MacroValue::Bool(formatted)))
            }
            // `formatString(s, pos)`: `s` read as a single-quoted string,
            // its `$` interpolations and all.
            "haxe.macro.MacroStringTools" | "MacroStringTools" if method == "formatString" => {
                let text = match args.first() {
                    Some(MacroValue::String(t)) => t.to_string(),
                    Some(other) => ast_bridge::unwrap_expr_value(other).to_display_string(),
                    None => String::new(),
                };
                let code = format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"));
                super::context_api::MacroContext::new()
                    .parse(&code, location)
                    .map(Some)
            }
            "haxe.macro.ExprTools" | "ExprTools"
                if matches!(method, "map" | "iter" | "toString") =>
            {
                self.expr_tools(method, args, location).map(Some)
            }
            "haxe.macro.TypeTools" | "TypeTools" => match method {
                "map" => {
                    let Some(ctx) = self.ctx_mut() else {
                        return Err(MacroError::NeedsTyper { location });
                    };
                    let id = args
                        .first()
                        .and_then(|v| ctx.coerce_type_value(v))
                        .ok_or_else(|| MacroError::TypeError {
                            message: "TypeTools.map expects a Type".to_string(),
                            location,
                        })?;
                    let children = ctx
                        .type_children(id)
                        .ok_or(MacroError::NeedsTyper { location })?;
                    let mapper = args.get(1).cloned().unwrap_or(MacroValue::Null);
                    let mut mapped = Vec::with_capacity(children.len());
                    for child in children {
                        let value = self.call_value(
                            mapper.clone(),
                            vec![MacroValue::Type(child)],
                            location,
                        )?;
                        let child = self
                            .ctx_mut()
                            .and_then(|ctx| ctx.coerce_type_value(&value))
                            .ok_or_else(|| MacroError::TypeError {
                                message: "TypeTools.map callback must return a Type".to_string(),
                                location,
                            })?;
                        mapped.push(child);
                    }
                    let rebuilt = self
                        .ctx_mut()
                        .and_then(|ctx| ctx.rebuild_type(id, &mapped))
                        .ok_or(MacroError::NeedsTyper { location })?;
                    Ok(Some(MacroValue::Type(rebuilt)))
                }
                "follow" | "followWithAbstracts" | "applyTypeParameters" => {
                    let Some(ctx) = self.ctx_mut() else {
                        return Err(MacroError::NeedsTyper { location });
                    };
                    ctx.dispatch(method, args, location).map(Some)
                }
                "toComplexType" => {
                    let result = match self.ctx_mut() {
                        Some(ctx) => ctx.dispatch("toComplexType", args, location)?,
                        None => return Err(MacroError::NeedsTyper { location }),
                    };
                    Ok(Some(result))
                }
                // `TypeTools.toString(t)` — the source-level spelling of a
                // typed Type ("Null<Int>", "String"). Answerable only while
                // the live typer is installed; its absence surfaces as the
                // deferral signal, same as Context.typeof.
                "toString" => {
                    // `TInst(c, tl)` rebuilt around a class handle takes its arguments from `tl`.
                    let rebuilt = match args.first() {
                        Some(a @ MacroValue::Enum(_, variant, _))
                            if matches!(&**variant, "TInst" | "TAbstract" | "TType" | "TEnum") =>
                        {
                            self.ctx_mut()
                                .and_then(|ctx| ctx.coerce_type_value(a))
                                .map(MacroValue::Type)
                        }
                        _ => None,
                    };
                    let subject = rebuilt.or_else(|| args.first().cloned());
                    match subject.as_ref() {
                        Some(MacroValue::Type(id)) => {
                            let rendered =
                                self.ctx_mut().and_then(|ctx| ctx.format_type(*id, false));
                            match rendered {
                                Some(text) => {
                                    Ok(Some(MacroValue::String(Arc::from(text.as_str()))))
                                }
                                None => Err(MacroError::NeedsTyper { location }),
                            }
                        }
                        // A `TFun` value, as `ClassField.overloads` gives.
                        Some(t @ MacroValue::Enum(_, variant, _)) if &**variant == "TFun" => {
                            let rendered = self.fun_type_string(t).map(|(text, _)| text);
                            match rendered {
                                Some(text) => {
                                    Ok(Some(MacroValue::String(Arc::from(text.as_str()))))
                                }
                                None => Err(MacroError::NeedsTyper { location }),
                            }
                        }
                        _ => Ok(Some(MacroValue::Null)),
                    }
                }
                _ => Ok(None),
            },
            "haxe.macro.ComplexTypeTools" | "ComplexTypeTools" => match method {
                // `ComplexTypeTools.toString(c)` — convert a ComplexType
                // back to its source-level Haxe representation. The full
                // Haxe stdlib delegates to `Printer.printComplexType`,
                // which we don't run; instead we extract the leaf type
                // name from the parser's `Type::Path { path: TypePath {
                // name, ... }, ... }` debug format that the macro
                // pipeline uses for the kind object's `type` field. This
                // handles the common cases (`Int`, `String`, `Bool`,
                // user classes) used by `@:build` introspection helpers
                // like tink.Json's `describe()`.
                "toString" => {
                    let raw = args.first().and_then(|v| v.as_string()).unwrap_or("");
                    let s = if let Some(idx) = raw.find("name: \"") {
                        let rest = &raw[idx + 7..];
                        rest.find('"').map(|end| &rest[..end]).unwrap_or("Dynamic")
                    } else if raw.is_empty() {
                        "Dynamic"
                    } else {
                        // Couldn't find the leaf — surface the raw form
                        // so the user can spot the inability to print.
                        raw
                    };
                    Ok(Some(MacroValue::String(Arc::from(s))))
                }
                // Upstream: `Context.resolveType(c, Context.currentPos())`.
                "toType" => match args.first() {
                    None | Some(MacroValue::Null) => Ok(Some(MacroValue::Null)),
                    Some(_) => match self.ctx_mut() {
                        Some(ctx) => ctx.dispatch("resolveType", args, location).map(Some),
                        None => Err(MacroError::NeedsTyper { location }),
                    },
                },
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn try_registered_static_call(
        &mut self,
        class_name: &str,
        method: &str,
        args: &[MacroValue],
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        let resolved = self.resolve_class_name(class_name);
        let Some(registry) = self.class_registry.clone() else {
            return Ok(None);
        };
        let Some(declared) = registry.find_static_method(&resolved, method) else {
            if registry
                .method_signature(&resolved, method)
                .is_some_and(|signature| signature.is_static)
            {
                return Err(MacroError::UnsupportedOperation {
                    operation: format!(
                        "macro host implementation for declared method {resolved}.{method}"
                    ),
                    location,
                });
            }
            return Ok(None);
        };
        if let Some(record) = &self.record
            && record.depth == self.call_depth
            && record.name == method
            && self.macro_class_stack.last().map(|owner| &**owner) == Some(class_name)
        {
            *record.target.lock().expect("call record lock poisoned") =
                Some((self.prepared_method(declared), false));
        }
        self.invoke_method(declared, args.to_vec(), None, location)
            .map(Some)
    }

    /// A static variable of `class` (default: the class whose macro is
    /// running), initialised on first read.
    fn read_class_static(
        &mut self,
        class: Option<&str>,
        name: &str,
    ) -> Result<Option<MacroValue>, MacroError> {
        let slot = {
            let Some(class_name) =
                class.or_else(|| self.macro_class_stack.last().map(|owner| &**owner))
            else {
                return Ok(None);
            };
            if class_name == "Math" {
                let constant = match name {
                    "PI" => Some(std::f64::consts::PI),
                    "NaN" => Some(f64::NAN),
                    "POSITIVE_INFINITY" => Some(f64::INFINITY),
                    "NEGATIVE_INFINITY" => Some(f64::NEG_INFINITY),
                    _ => None,
                };
                if let Some(value) = constant {
                    return Ok(Some(MacroValue::Float(value)));
                }
            }
            self.static_slot(class_name, name)
        };
        let Some(slot) = slot else {
            return Ok(None);
        };
        self.read_slot(&slot)
    }

    /// The value of a static variable, initialised on first read.
    fn read_slot(&mut self, slot: &Arc<StaticSlot>) -> Result<Option<MacroValue>, MacroError> {
        let Some(registry) = &self.class_registry else {
            return Ok(None);
        };
        if let Some(value) = registry.static_value(&slot.key) {
            return Ok(Some(value));
        }
        if super::parallel::refuse() {
            // Initialising a static is a write the caller has to make.
            return Err(MacroError::TimeBudgetExceeded {
                location: SourceLocation::unknown(),
            });
        }
        let registry = Arc::clone(registry);
        let caller_imports = slot
            .scope
            .as_ref()
            .map(|(imports, _)| std::mem::replace(&mut self.import_map, Arc::clone(imports)));
        let caller_source = slot
            .scope
            .as_ref()
            .map(|(_, source)| self.source_file.replace(source.clone()));
        self.macro_class_stack
            .push(Arc::from(slot.qualified.as_str()));
        let result = self.eval_expr(&slot.init).and_then(|value| {
            self.coerce_value(value, slot.hint.as_ref(), SourceLocation::unknown())
        });
        self.macro_class_stack.pop();
        if let Some(imports) = caller_imports {
            self.import_map = imports;
        }
        if let Some(source) = caller_source {
            self.source_file = source;
        }
        let value = result?;
        registry.set_static(slot.key.clone(), value.clone());
        Ok(Some(value))
    }

    /// Where the static `name` of `class_name` lives, looked up once.
    fn static_slot(&self, class_name: &str, name: &str) -> Option<Arc<StaticSlot>> {
        if let Some(known) = self
            .static_slots
            .borrow()
            .get(class_name)
            .and_then(|slots| slots.get(name))
        {
            return known.clone();
        }
        let registry = self.class_registry.as_ref()?;
        let slot = registry
            .find_static_var(class_name, name)
            .map(|(qualified, init)| {
                let class = registry.find_executable_class(&qualified);
                Arc::new(StaticSlot {
                    key: format!("{qualified}.{name}"),
                    scope: class.map(|class| {
                        (
                            Arc::clone(&class.imports),
                            Arc::from(class.source_file.as_str()),
                        )
                    }),
                    hint: class.and_then(|class| class.field_types.get(name)).cloned(),
                    qualified,
                    init,
                })
            });
        self.static_slots
            .borrow_mut()
            .entry(class_name.to_string())
            .or_default()
            .insert(name.to_string(), slot.clone());
        slot
    }

    /// The `this` of the running instance method, with the arity of its
    /// class's instance method `name`; None when there is no such method.
    fn this_with_method(&self, name: &str) -> Option<(Shared<ObjectFields>, usize)> {
        let MacroValue::Object(this) = self.env.get("this")? else {
            return None;
        };
        let class = this.read().get("__type__")?.as_string()?.to_string();
        let method = self
            .class_registry
            .as_ref()?
            .find_instance_method(&class, name)?;
        Some((this, method.params.len()))
    }

    /// Store to a static variable of the running macro's class; false when
    /// there is none of that name.
    fn write_class_static(&mut self, name: &str, value: MacroValue) -> bool {
        let Some(class_name) = self.macro_class_stack.last().cloned() else {
            return false;
        };
        let Some(registry) = self.class_registry.clone() else {
            return false;
        };
        let Some((qualified, _)) = registry.find_static_var(&class_name, name) else {
            return false;
        };
        registry.set_static(format!("{}.{}", qualified, name), value);
        true
    }

    /// Haxe's spelling of a function type, and whether `t` is one. A `TFun`
    /// value prints its argument names: `(x : Int) -> String`, one unnamed
    /// argument as `Int -> String`.
    fn fun_type_string(&mut self, t: &MacroValue) -> Option<(String, bool)> {
        match t {
            MacroValue::Enum(_, variant, payload) if &**variant == "TFun" => {
                let MacroValue::Array(args) = payload.first()? else {
                    return None;
                };
                let mut parts = Vec::with_capacity(args.read().len());
                let mut named = false;
                for arg in args.read().iter() {
                    // `{name, opt, t}`, or a bare type for an unnamed argument.
                    let fields;
                    let (name, opt, t) = match arg {
                        MacroValue::Object(arg) => {
                            fields = arg.read();
                            (
                                fields.get("name").and_then(|n| n.as_string()).unwrap_or(""),
                                matches!(fields.get("opt"), Some(MacroValue::Bool(true))),
                                fields.get("t")?,
                            )
                        }
                        other => ("", false, other),
                    };
                    let t = self.fun_part_string(t, true)?;
                    let opt = if opt { "?" } else { "" };
                    named |= !name.is_empty();
                    parts.push(if name.is_empty() {
                        format!("{opt}{t}")
                    } else {
                        format!("{opt}{name} : {t}")
                    });
                }
                let ret = self.fun_part_string(payload.get(1)?, false)?;
                let text = match parts.as_slice() {
                    [] => format!("() -> {ret}"),
                    [only] if !named => format!("{only} -> {ret}"),
                    _ => format!("({}) -> {ret}", parts.join(", ")),
                };
                Some((text, true))
            }
            MacroValue::Type(id) => {
                let ctx = self.ctx_mut()?;
                let text = ctx.format_type(*id, false)?;
                let is_fun = ctx
                    .project_type(*id)
                    .is_some_and(|(variant, _)| variant == "TFun");
                Some((text, is_fun))
            }
            _ => None,
        }
    }

    /// A type inside a function type: parenthesised when it is a function,
    /// and when it is `Void` in argument position.
    fn fun_part_string(&mut self, t: &MacroValue, argument: bool) -> Option<String> {
        let (text, is_fun) = self.fun_type_string(t)?;
        Some(if is_fun || (argument && text == "Void") {
            format!("({text})")
        } else {
            text
        })
    }

    /// What a catch binds: the thrown value itself, or for an error the
    /// compiler raised, a `haxe.macro.Error` shaped object.
    fn caught_value(e: &MacroError) -> MacroValue {
        match e {
            MacroError::Thrown { value, .. } => (**value).clone(),
            other => {
                let mut fields = ObjectFields::new();
                fields.insert(
                    "message".to_string(),
                    MacroValue::String(Arc::from(Self::error_message(other).as_str())),
                );
                fields.insert("pos".to_string(), MacroValue::Position(other.location()));
                fields.insert("childErrors".to_string(), MacroValue::Null);
                fields.insert(
                    "__type__".to_string(),
                    MacroValue::String(Arc::from("haxe.macro.Error")),
                );
                MacroValue::object(fields)
            }
        }
    }

    /// An error's message as haxe reports it, without the interpreter's framing.
    fn error_message(e: &MacroError) -> String {
        match e {
            MacroError::TypeError { message, .. }
            | MacroError::RuntimeError { message, .. }
            | MacroError::ContextError { message, .. }
            | MacroError::ReificationError { message, .. } => message.clone(),
            other => other.to_string(),
        }
    }

    /// Whether a catch clause's type admits a Haxe exception.
    fn catch_admits(&self, catch: &parser::Catch, e: &MacroError) -> bool {
        let name = match &catch.type_hint {
            None => return true,
            Some(parser::Type::Path { path, .. }) => {
                let mut parts = path.package.clone();
                parts.push(path.name.clone());
                if let Some(sub) = &path.sub {
                    parts.push(sub.clone());
                }
                parts.join(".")
            }
            Some(_) => return true,
        };
        let short = name.rsplit('.').next().unwrap_or(&name);
        if matches!(short, "Dynamic" | "Any") {
            return true;
        }
        match e {
            MacroError::NeedsTyper { .. }
            | MacroError::NeedsModule { .. }
            | MacroError::PreviewPending { .. } => false,
            MacroError::Thrown { value, .. } => match short {
                "String" => matches!(**value, MacroValue::String(_)),
                "Int" => matches!(**value, MacroValue::Int(_)),
                "Float" => matches!(**value, MacroValue::Int(_) | MacroValue::Float(_)),
                "Bool" => matches!(**value, MacroValue::Bool(_)),
                _ => {
                    catch
                        .type_hint
                        .as_ref()
                        .is_some_and(|ty| self.value_matches_type(value, ty))
                        || value
                            .as_object()
                            .and_then(|object| object.get("__type__").cloned())
                            .is_some_and(|owner| {
                                owner
                                    .as_string()
                                    .is_some_and(|owner| !owner.contains('.') && owner == short)
                            })
                }
            },
            // The interpreter's own failures are haxe.macro.Error values; a
            // user class of the same short name does not catch them.
            _ => {
                let resolved = self.resolve_class_name(&name);
                match resolved.as_str() {
                    "haxe.Exception" | "haxe.macro.Error" | "haxe.macro.Expr.Error" => true,
                    "Error" | "Exception" => self
                        .class_registry
                        .as_ref()
                        .is_none_or(|registry| registry.find_class(&resolved).is_none()),
                    _ => false,
                }
            }
        }
    }

    /// `place.method(args)`: an abstract method that reassigns `this`
    /// stores the new value back into `place`.
    fn method_call_in_place(
        &mut self,
        place: &Expr,
        receiver: &MacroValue,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.updated_this = None;
        if matches!(receiver, MacroValue::Null)
            && let Some(value) = self.call_inline_on_null(place, method, args.clone(), location)?
        {
            return Ok(value);
        }
        let result = self.method_call(receiver, method, args, location)?;
        if let Some(updated) = self.updated_this.take()
            && matches!(receiver, MacroValue::Abstract(..))
            && matches!(
                place.kind,
                ExprKind::Ident(_) | ExprKind::Field { .. } | ExprKind::Index { .. }
            )
        {
            self.assign_place(place, updated, location)?;
        }
        Ok(result)
    }

    /// Haxe gives an argument to the next parameter it unifies with, so an
    /// optional parameter that cannot take the value is skipped and left null.
    /// Only a basic or array type is judged to reject a value; the value goes
    /// to the first later optional parameter that does not reject it.
    fn align_optional_arguments(
        &self,
        params: &[MacroParam],
        args: Vec<MacroValue>,
    ) -> Vec<MacroValue> {
        if args.len() >= params.len() {
            return args;
        }
        let skippable =
            |param: &MacroParam| (param.optional || param.default_value.is_some()) && !param.rest;
        let rejects = |value: &MacroValue, param: &MacroParam| {
            !matches!(
                value,
                MacroValue::Null | MacroValue::Abstract(..) | MacroValue::Expr(_)
            ) && param.type_hint.as_ref().is_some_and(|ty| {
                matches!(ty, parser::Type::Path { path, .. }
                    if path.package.is_empty()
                        && matches!(path.name.as_str(), "Array" | "String" | "Int" | "Float" | "Bool"))
                    && !self.value_matches_type(value.underlying(), ty)
            })
        };
        let mut aligned = Vec::with_capacity(params.len());
        let mut at = 0;
        for value in args {
            while let Some(param) = params.get(at)
                && skippable(param)
                && rejects(&value, param)
                && params[at + 1..]
                    .iter()
                    .take_while(|next| skippable(next))
                    .any(|next| !rejects(&value, next))
            {
                aligned.push(MacroValue::Null);
                at += 1;
            }
            aligned.push(value);
            at += 1;
        }
        aligned
    }

    /// `place.method(args)` where `place` reads null and `method` is an `inline`
    /// instance method of the class declared for it: the inlined body runs with
    /// `this` null, as in Haxe.
    fn call_inline_on_null(
        &mut self,
        place: &Expr,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        let Some(registry) = self.class_registry.clone() else {
            return Ok(None);
        };
        let Some(declared) = self.declared_class_of(place, 0) else {
            return Ok(None);
        };
        match registry.find_instance_method(&declared, method) {
            Some(inline) if inline.is_inline => self
                .invoke_method(inline, args, Some(MacroValue::Null), location)
                .map(Some),
            _ => Ok(None),
        }
    }

    /// The class a receiver is declared as: `this`, a field of the running
    /// class, a parameter of one of its methods (when every declaration of that
    /// name agrees), or a field of such a receiver.
    fn declared_class_of(&mut self, place: &Expr, depth: usize) -> Option<String> {
        if depth > 8 {
            return None;
        }
        let registry = self.class_registry.clone()?;
        let owner = self.macro_class_stack.last().cloned()?;
        match &place.kind {
            ExprKind::This => Some(owner.to_string()),
            ExprKind::Ident(name) => {
                let class = registry.find_executable_class(&owner)?;
                // Bytecode keeps its locals out of the environment, so a name
                // that is no field of the class is a local either way.
                if self.env.get(name).is_none()
                    && let Some(hint) = class.field_types.get(name).cloned()
                {
                    return self.class_of_hint(&hint, &owner);
                }
                let hints: Vec<parser::Type> = class
                    .instance_methods
                    .values()
                    .chain(class.static_methods.values())
                    .chain(class.constructor.as_ref())
                    .flat_map(|method| method.params.iter())
                    .filter(|param| param.name == *name)
                    .filter_map(|param| param.type_hint.clone())
                    .collect();
                let mut classes = hints
                    .iter()
                    .map(|hint| self.class_of_hint(hint, &owner))
                    .collect::<Option<Vec<_>>>()?
                    .into_iter();
                let first = classes.next()?;
                classes.all(|other| other == first).then_some(first)
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                let base_class = self.declared_class_of(base, depth + 1)?;
                let hint = registry
                    .find_executable_class(&base_class)?
                    .field_types
                    .get(field)?
                    .clone();
                self.class_of_hint(&hint, &base_class)
            }
            _ => None,
        }
    }

    /// The class a declared type names, read in the scope of class `scope`.
    fn class_of_hint(&mut self, hint: &parser::Type, scope: &str) -> Option<String> {
        let parser::Type::Path { path, .. } = hint else {
            return None;
        };
        if !path.package.is_empty() {
            return Some(format!("{}.{}", path.package.join("."), path.name));
        }
        let registry = self.class_registry.clone()?;
        let class = registry.find_executable_class(scope)?;
        if path.name == class.name {
            return Some(scope.to_string());
        }
        self.macro_class_stack.push(Arc::from(scope));
        let previous = std::mem::replace(&mut self.import_map, class.imports.clone());
        let resolved = self.resolve_class_name(&path.name);
        self.import_map = previous;
        self.macro_class_stack.pop();
        if registry.find_executable_class(&resolved).is_some() {
            return Some(resolved);
        }
        // A class of the same package needs no import.
        let (package, _) = scope.rsplit_once('.')?;
        let sibling = format!("{package}.{}", path.name);
        registry.find_executable_class(&sibling).map(|_| sibling)
    }

    /// Call a method on a value
    fn method_call(
        &mut self,
        base: &MacroValue,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if let MacroValue::Object(object) = base
            && object.read().contains_key("__meta__")
            && matches!(method, "get" | "has" | "extract" | "add" | "remove")
        {
            return self.object_method(object, method, args, location);
        }
        if let MacroValue::Abstract(owner, inner) = base {
            if self
                .class_registry
                .as_ref()
                .and_then(|registry| registry.find_instance_method(owner, method))
                .is_some()
            {
                self.updated_this = None;
                let result =
                    self.invoke_abstract(owner, inner.as_ref().clone(), method, args, location);
                self.updated_this = self
                    .updated_this
                    .take()
                    .map(|this| MacroValue::Abstract(owner.clone(), Arc::new(this)));
                return result;
            }
            return self.method_call(inner, method, args, location);
        }
        // `using haxe.macro.ExprTools` on an expression value.
        if is_expr_value(base) && matches!(method, "map" | "iter" | "toString") {
            let mut all = vec![base.clone()];
            all.extend(args);
            return self.expr_tools(method, &all, location);
        }
        if !matches!(
            base,
            MacroValue::String(_) | MacroValue::Array(_) | MacroValue::Map(_)
        ) && !(matches!(base, MacroValue::Type(_)) && is_type_tools_forward(method))
            && !matches!(base,MacroValue::Object(object) if object.read().contains_key(method) || object.read().get("__type__").and_then(MacroValue::as_string).is_some_and(|owner| self.class_registry.as_ref().and_then(|registry|registry.find_instance_method(owner,method)).is_some()))
            && let Some(value) = self.try_extension(base, method, &args, location)?
        {
            return Ok(value);
        }
        // Unwrap Expr-wrapped values so method calls work on concrete types
        // (e.g., s.charAt(0) where s is MacroValue::Expr(String("hello")))
        let unwrapped = if matches!(base, MacroValue::Expr(_)) {
            let u = ast_bridge::unwrap_expr_value(base);
            if matches!(u, MacroValue::Expr(_)) {
                None
            } else {
                Some(u)
            }
        } else {
            None
        };
        let base = unwrapped.as_ref().unwrap_or(base);

        // Check for static method calls (e.g., Std.string(), Math.abs())
        if let MacroValue::Class(name) = base {
            let found = match self.try_static_call(name, method, &args, location)? {
                Some(value) => Some(value),
                None => self.enum_tools_call(name, method, &args, location)?,
            };
            return found.ok_or_else(|| MacroError::TypeError {
                message: format!("Class {name} has no static method '{method}'"),
                location,
            });
        }
        if let MacroValue::String(s) = base {
            if matches!(method, "fastCodeAt" | "unsafeCodeAt") && args.len() == 1 {
                let index = args.first().and_then(MacroValue::as_int).unwrap_or(0);
                let code = usize::try_from(index)
                    .ok()
                    .and_then(|index| self.characters.at(s, index));
                return Ok(MacroValue::Int(
                    code.map_or(-1, |character| character as i64),
                ));
            }
            let mut args = args;
            if matches!(
                method,
                "indexOf"
                    | "lastIndexOf"
                    | "split"
                    | "replace"
                    | "startsWith"
                    | "endsWith"
                    | "contains"
            ) {
                let string_type = parser::Type::Path {
                    path: parser::TypePath {
                        package: Vec::new(),
                        name: "String".into(),
                        sub: None,
                    },
                    params: vec![],
                    span: Span::default(),
                };
                for argument in args
                    .iter_mut()
                    .take(if method == "replace" { 2 } else { 1 })
                {
                    *argument =
                        self.coerce_value(argument.clone(), Some(&string_type), location)?;
                }
            }
            // Not a String method: a `using StringTools` extension, then any
            // other `using` extension in scope.
            return match self.string_method(s, method, args.clone(), location) {
                Err(unsupported @ MacroError::UnsupportedOperation { .. }) => {
                    let mut all = vec![base.clone()];
                    all.extend(args.iter().cloned());
                    if let Some(value) =
                        self.try_static_call("std.StringTools", method, &all, location)?
                    {
                        return Ok(value);
                    }
                    Ok(self
                        .try_extension(base, method, &args, location)?
                        .ok_or(unsupported)?)
                }
                other => other,
            };
        }

        match base {
            MacroValue::Type(id) if method == "get" && args.is_empty() => {
                let view = self
                    .ctx_mut()
                    .and_then(|ctx| ctx.type_ref_view(*id))
                    .ok_or(MacroError::NeedsTyper { location })?;
                Ok(match self.class_registry.as_ref() {
                    Some(registry) => {
                        let context = &mut self.macro_context;
                        let mut typed =
                            |id, is_static| context.as_mut()?.type_members_view(id, is_static);
                        registry.enrich_class_view(view, *id, &mut typed)
                    }
                    None => view,
                })
            }
            // `haxe.macro.Type` is an enum: its value tools read the constructor
            // view the typer gives the type.
            MacroValue::Type(id) if enum_value_tool(method).is_some() => {
                let (variant, payload) = self
                    .ctx_mut()
                    .and_then(|ctx| ctx.project_type(*id))
                    .ok_or(MacroError::NeedsTyper { location })?;
                match method {
                    "getName" => Ok(MacroValue::from_str(&variant)),
                    "getIndex" => Ok(MacroValue::Int(
                        TYPE_CONSTRUCTORS
                            .iter()
                            .position(|name| *name == variant)
                            .map_or(-1, |index| index as i64),
                    )),
                    "getParameters" => Ok(MacroValue::array(payload)),
                    _ => {
                        let same = match args.first() {
                            Some(MacroValue::Type(other)) => {
                                other == id
                                    || self
                                        .ctx_mut()
                                        .and_then(|ctx| ctx.project_type(*other))
                                        .is_some_and(|(name, parameters)| {
                                            name == variant
                                                && parameters.len() == payload.len()
                                                && parameters
                                                    .iter()
                                                    .zip(&payload)
                                                    .all(|(a, b)| a.haxe_equals(b))
                                        })
                            }
                            _ => false,
                        };
                        Ok(MacroValue::Bool(same))
                    }
                }
            }
            MacroValue::Type(_) if is_type_tools_forward(method) => {
                let mut all = vec![base.clone()];
                all.extend(args);
                self.try_static_call("haxe.macro.TypeTools", method, &all, location)?
                    .ok_or_else(|| MacroError::UnsupportedOperation {
                        operation: format!("TypeTools.{}", method),
                        location,
                    })
            }
            // Not an Array method: a `using` extension in scope (`Lambda.has`).
            MacroValue::Array(arr) => {
                match self.array_method(arr, method, args.clone(), location) {
                    Err(unsupported @ MacroError::UnsupportedOperation { .. }) => Ok(self
                        .try_extension(base, method, &args, location)?
                        .ok_or(unsupported)?),
                    other => other,
                }
            }
            MacroValue::Map(_) => {
                base.map_method(method, &args)
                    .ok_or_else(|| MacroError::UnsupportedOperation {
                        operation: format!("Map.{method}"),
                        location,
                    })
            }
            MacroValue::Object(obj) => {
                // Check if the field is a function
                if let Some(MacroValue::Function(func)) = obj.read().get(method) {
                    self.call_function(func, args, location)
                } else if method == "get"
                    && args.is_empty()
                    && obj.read().contains_key("__members__")
                {
                    // The typer's entries come from the live typer, which a
                    // speculation does not have.
                    super::parallel::abort();
                    let context = &mut self.macro_context;
                    let mut typed =
                        |id, is_static| context.as_mut()?.type_members_view(id, is_static);
                    match self.class_registry.as_ref() {
                        Some(registry) => registry.members_of(obj, &mut typed),
                        None => typed_members_of(obj, &mut typed),
                    }
                    .ok_or_else(|| MacroError::TypeError {
                        message: "the members of this type are no longer known".into(),
                        location,
                    })
                } else if method == "get" && args.is_empty() && obj.read().contains_key("__ref__") {
                    Ok(obj
                        .read()
                        .get("__ref__")
                        .cloned()
                        .unwrap_or(MacroValue::Null))
                } else if method == "get"
                    && args.is_empty()
                    && !obj.read().contains_key("get")
                    && !obj.read().contains_key("__meta__")
                {
                    // `Ref<T>.get()`: the interpreter holds the referenced
                    // value itself.
                    Ok(base.clone())
                } else {
                    self.object_method(obj, method, args, location)
                }
            }
            // `haxe.EnumValueTools`, which every module is `using`: the `Type`
            // function each tool forwards to, the value first.
            MacroValue::Enum(..) if enum_value_tool(method).is_some() => {
                let forward = enum_value_tool(method).unwrap_or_default();
                let mut forwarded = vec![base.clone()];
                forwarded.extend(args);
                self.try_static_call("std.Type", forward, &forwarded, location)?
                    .ok_or_else(|| MacroError::UnsupportedOperation {
                        operation: format!("Type.{forward}"),
                        location,
                    })
            }
            // Not a method of the value: a `using` extension in scope.
            _ => match self.try_extension(base, method, &args, location)? {
                Some(value) => Ok(value),
                None => Err(MacroError::TypeError {
                    message: format!("cannot call method '{}' on {}", method, base.type_name()),
                    location,
                }),
            },
        }
    }

    /// Built-in array methods. Mutating methods change the array in place.
    fn array_method(
        &mut self,
        array: &Shared<Vec<MacroValue>>,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let arr = array.read();
        match method {
            "length" => Ok(MacroValue::Int(arr.len() as i64)),
            // `haxe.Rest<T>.toArray()`: a rest parameter is held as an array.
            "toArray" | "copy" => Ok(MacroValue::Array(array.copy())),
            "push" => {
                drop(arr);
                Ok(MacroValue::Int(array.write(|values| {
                    values.extend(args);
                    values.len() as i64
                })))
            }
            "pop" => {
                drop(arr);
                Ok(array.write(Vec::pop).unwrap_or(MacroValue::Null))
            }
            "shift" => {
                drop(arr);
                Ok(array.write(|values| {
                    if values.is_empty() {
                        MacroValue::Null
                    } else {
                        values.remove(0)
                    }
                }))
            }
            "unshift" => {
                drop(arr);
                let value = args.into_iter().next().unwrap_or(MacroValue::Null);
                array.write(|values| values.insert(0, value));
                Ok(MacroValue::Null)
            }
            "insert" => {
                drop(arr);
                let mut args = args.into_iter();
                let position = args.next();
                let value = args.next().unwrap_or(MacroValue::Null);
                array.write(|values| {
                    let len = values.len() as i64;
                    let at = match position {
                        Some(MacroValue::Int(i)) if i < 0 => (len + i).max(0),
                        Some(MacroValue::Int(i)) => i.min(len),
                        _ => len,
                    };
                    values.insert(at as usize, value);
                });
                Ok(MacroValue::Null)
            }
            "remove" => {
                // Compared outside the write: an element may be this array.
                let needle = args.first().unwrap_or(&MacroValue::Null);
                let index = arr.iter().position(|item| item.haxe_equals(needle));
                drop(arr);
                if let Some(index) = index {
                    array.write(|values| values.remove(index));
                }
                Ok(MacroValue::Bool(index.is_some()))
            }
            "splice" => {
                drop(arr);
                let int = |value: Option<&MacroValue>| value.and_then(MacroValue::as_int);
                let (position, count) = (int(args.first()), int(args.get(1)));
                Ok(MacroValue::array(array.write(|values| {
                    let len = values.len() as i64;
                    let start = match position.unwrap_or(0) {
                        i if i < 0 => (len + i).max(0),
                        i => i.min(len),
                    };
                    let end = (start + count.unwrap_or(0).max(0)).min(len);
                    values.drain(start as usize..end as usize).collect()
                })))
            }
            "resize" => {
                drop(arr);
                let len = args
                    .first()
                    .and_then(MacroValue::as_int)
                    .unwrap_or(0)
                    .max(0);
                array.write(|values| values.resize(len as usize, MacroValue::Null));
                Ok(MacroValue::Null)
            }
            "reverse" => {
                drop(arr);
                array.write(|values| values.reverse());
                Ok(MacroValue::Null)
            }
            "sort" => {
                let mut items = arr.to_vec();
                drop(arr);
                let comparator = args.first().cloned();
                let mut failure = None;
                items.sort_by(|a, b| {
                    if failure.is_some() {
                        return std::cmp::Ordering::Equal;
                    }
                    let Some(cmp) = comparator.clone() else {
                        return std::cmp::Ordering::Equal;
                    };
                    match self.call_value(cmp, vec![a.clone(), b.clone()], location) {
                        Ok(MacroValue::Int(n)) => n.cmp(&0),
                        Ok(MacroValue::Float(f)) => {
                            f.partial_cmp(&0.0).unwrap_or(std::cmp::Ordering::Equal)
                        }
                        Ok(_) => std::cmp::Ordering::Equal,
                        Err(e) => {
                            failure = Some(e);
                            std::cmp::Ordering::Equal
                        }
                    }
                });
                if let Some(e) = failure {
                    return Err(e);
                }
                array.set(items);
                Ok(MacroValue::Null)
            }
            "concat" => {
                let mut new_arr = arr.to_vec();
                for arg in args {
                    if let Some(other) = arg.as_array() {
                        new_arr.extend(other.iter().cloned());
                    }
                }
                Ok(MacroValue::array(new_arr))
            }
            "join" => {
                let sep = args.first().and_then(|a| a.as_string()).unwrap_or(",");
                let parts: Vec<String> = arr.iter().map(|v| v.to_display_string()).collect();
                Ok(MacroValue::String(Arc::from(parts.join(sep).as_str())))
            }
            "toString" => Ok(MacroValue::from_string(
                MacroValue::Array(array.clone()).to_display_string(),
            )),
            "map" => {
                if let Some(MacroValue::Function(func)) = args.first() {
                    Ok(MacroValue::array(self.apply_each(func, &arr, location)?))
                } else {
                    Err(MacroError::TypeError {
                        message: "Array.map() requires a function argument".to_string(),
                        location,
                    })
                }
            }
            "filter" => {
                if let Some(MacroValue::Function(func)) = args.first() {
                    let kept = self.apply_each(func, &arr, location)?;
                    Ok(MacroValue::array(
                        arr.iter()
                            .zip(kept)
                            .filter(|(_, keep)| keep.is_truthy())
                            .map(|(item, _)| item.clone())
                            .collect(),
                    ))
                } else {
                    Err(MacroError::TypeError {
                        message: "Array.filter() requires a function argument".to_string(),
                        location,
                    })
                }
            }
            "indexOf" => {
                let needle = args.first().unwrap_or(&MacroValue::Null);
                for (i, item) in arr.iter().enumerate() {
                    if item.haxe_equals(needle) {
                        return Ok(MacroValue::Int(i as i64));
                    }
                }
                Ok(MacroValue::Int(-1))
            }
            "contains" => {
                let needle = args.first().unwrap_or(&MacroValue::Null);
                Ok(MacroValue::Bool(
                    arr.iter().any(|item| item.haxe_equals(needle)),
                ))
            }
            "lastIndexOf" => {
                let needle = args.first().unwrap_or(&MacroValue::Null);
                Ok(MacroValue::Int(
                    arr.iter()
                        .rposition(|item| item.haxe_equals(needle))
                        .map_or(-1, |i| i as i64),
                ))
            }
            "iterator" => Ok(MacroValue::array_iterator(MacroValue::Array(array.clone()))),
            "slice" => {
                let len = arr.len() as i64;
                let norm = |v: Option<&MacroValue>, default: i64| match v {
                    Some(MacroValue::Int(i)) if *i < 0 => (len + i).max(0),
                    Some(MacroValue::Int(i)) => (*i).min(len),
                    _ => default,
                };
                let start = norm(args.first(), 0) as usize;
                let end = norm(args.get(1), len) as usize;
                Ok(MacroValue::array(if start < end {
                    arr[start..end].to_vec()
                } else {
                    Vec::new()
                }))
            }
            _ => Err(MacroError::UnsupportedOperation {
                operation: format!("Array.{}()", method),
                location,
            }),
        }
    }

    /// Built-in string methods
    fn string_method(
        &self,
        s: &Arc<str>,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        match method {
            "charCodeAt" => {
                let index = args.first().and_then(MacroValue::as_int).unwrap_or(0);
                Ok(usize::try_from(index)
                    .ok()
                    .and_then(|index| self.characters.at(s, index))
                    .map_or(MacroValue::Null, |character| {
                        MacroValue::Int(character as i64)
                    }))
            }
            "length" => Ok(MacroValue::Int(self.characters.len(s) as i64)),
            "charAt" => {
                let idx = args.first().and_then(|a| a.as_int()).unwrap_or(0) as usize;
                Ok(MacroValue::String(match self.characters.at(s, idx) {
                    Some(c) if c.is_ascii() => ascii_string(c),
                    Some(c) => Arc::from(c.to_string().as_str()),
                    None => Arc::from(""),
                }))
            }
            "indexOf" | "lastIndexOf" => {
                let needle = args.first().and_then(|a| a.as_string()).unwrap_or("");
                Ok(MacroValue::Int(super::strings::search(
                    s,
                    needle,
                    args.get(1).and_then(MacroValue::as_int),
                    method == "lastIndexOf",
                )))
            }
            "split" => {
                let delim = args.first().and_then(|a| a.as_string()).unwrap_or("");
                let parts: Vec<MacroValue> = s
                    .split(delim)
                    .map(|part| MacroValue::String(Arc::from(part)))
                    .collect();
                Ok(MacroValue::array(parts))
            }
            "substring" => {
                // Haxe `String.substring(startIndex, endIndex)` — chars from
                // startIndex up to (but not including) endIndex.
                let start = args.first().and_then(|a| a.as_int()).unwrap_or(0).max(0) as usize;
                let end = args
                    .get(1)
                    .and_then(|a| a.as_int())
                    .map(|e| e.max(0) as usize)
                    .unwrap_or(s.len());
                let take = end.saturating_sub(start);
                let result: String = s.chars().skip(start).take(take).collect();
                Ok(MacroValue::String(Arc::from(result.as_str())))
            }
            "substr" => {
                // Haxe `String.substr(pos, ?len)` — `len` characters starting
                // at `pos`. Critically *not* the same as `substring(start, end)`:
                // the second argument is a LENGTH, not an end index. Treating
                // them identically caused tink.Json's `s.substr(pos, 4) ==
                // "true"` literal-detection to read only 3 characters and
                // miss every keyword.
                let pos = args.first().and_then(|a| a.as_int()).unwrap_or(0);
                let s_len = self.characters.len(s) as i64;
                // Negative `pos` counts from the end (Haxe spec).
                let start = if pos < 0 {
                    (s_len + pos).max(0) as usize
                } else {
                    (pos as usize).min(s_len as usize)
                };
                let len = match args.get(1).and_then(|a| a.as_int()) {
                    Some(n) if n < 0 => {
                        // Negative length: stop at `len` from the end.
                        let absn = (-n) as i64;
                        (s_len - start as i64 - absn).max(0) as usize
                    }
                    Some(n) => n as usize,
                    None => s_len as usize - start,
                };
                let result: String = s.chars().skip(start).take(len).collect();
                Ok(MacroValue::String(Arc::from(result.as_str())))
            }
            "toUpperCase" => Ok(MacroValue::String(Arc::from(s.to_uppercase().as_str()))),
            "toLowerCase" => Ok(MacroValue::String(Arc::from(s.to_lowercase().as_str()))),
            "toString" => Ok(MacroValue::String(s.clone())),
            _ => Err(MacroError::UnsupportedOperation {
                operation: format!("String.{}()", method),
                location,
            }),
        }
    }

    /// Built-in object methods
    fn object_method(
        &mut self,
        object: &Shared<ObjectFields>,
        method: &str,
        _args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let obj = object.read();
        if obj.get("__type__").and_then(MacroValue::as_string)
            == Some("haxe.iterators.ArrayIterator")
            && let Some(MacroValue::Array(array)) = obj.get("array")
            && let Some(MacroValue::Int(current)) = obj.get("current")
        {
            if method == "hasNext" {
                return Ok(MacroValue::Bool((*current as usize) < array.read().len()));
            }
            if method == "next" {
                let item = array
                    .read()
                    .get(*current as usize)
                    .cloned()
                    .unwrap_or(MacroValue::Null);
                let next = MacroValue::Int(current + 1);
                drop(obj);
                object.write(|fields| fields.insert("current".into(), next));
                return Ok(item);
            }
        }
        if obj.get("__type__").and_then(MacroValue::as_string) == Some("IntIterator") {
            let min = obj.get("min").and_then(MacroValue::as_int).unwrap_or(0);
            let max = obj.get("max").and_then(MacroValue::as_int).unwrap_or(0);
            if method == "hasNext" {
                return Ok(MacroValue::Bool(min < max));
            }
            if method == "next" {
                drop(obj);
                object.write(|fields| fields.insert("min".into(), MacroValue::Int(min + 1)));
                return Ok(MacroValue::Int(min));
            }
        }
        // `ClassField.expr()`: the typed body, where one was built.
        if method == "expr"
            && _args.is_empty()
            && let Some(typed) = obj.get("__expr__")
        {
            return Ok(typed.clone());
        }
        if method == "expr"
            && _args.is_empty()
            && let Some(source) = obj.get("__field_expr__")
        {
            let MacroValue::Expr(source) = source else {
                return Ok(MacroValue::Null);
            };
            let position = match obj.get("pos") {
                Some(MacroValue::Position(pos)) => *pos,
                _ => location,
            };
            let typed = self
                .ctx_mut()
                .ok_or(MacroError::NeedsTyper { location })?
                .type_expr(&source.read(), position)?;
            if obj.get("__enum_value__") == Some(&MacroValue::Bool(true))
                && let (Some(ty), MacroValue::Object(fields)) = (obj.get("type"), &typed)
                && fields.read().get("t") != Some(ty)
            {
                let mut fields = fields.read().as_ref().clone();
                fields.insert("t".to_string(), ty.clone());
                fields.insert(
                    "expr".to_string(),
                    MacroValue::Enum(
                        Arc::from("TypedExprDef"),
                        Arc::from("TCast"),
                        Arc::new(vec![typed, MacroValue::Null]),
                    ),
                );
                return Ok(MacroValue::object(fields));
            }
            return Ok(typed);
        }
        // `.get()` on plain objects acts as a Ref/Null<T> dereference — it
        // returns the object itself. This lets Haxe macro idioms like
        // `Context.getLocalClass().get().name` work when the underlying
        // class is modeled as an Object.
        // A `MetaAccess`: the entries behind `get()`, `has(name)`, `extract(name)`.
        if let Some(MacroValue::Array(entries)) = obj.get("__meta__") {
            let owner = obj.get("__meta_owner__").and_then(MacroValue::as_string);
            let entries = owner
                .and_then(|owner| self.class_registry.as_ref()?.metadata_overlay(owner))
                .and_then(|value| {
                    if let MacroValue::Array(entries) = value {
                        Some(entries)
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| entries.clone());
            let wanted = _args.first().map(|n| n.to_display_string());
            let named = |e: &MacroValue| match (e, &wanted) {
                (MacroValue::Object(o), Some(w)) => {
                    o.read()
                        .get("name")
                        .map(|n| n.to_display_string())
                        .as_deref()
                        == Some(w.as_str())
                }
                _ => false,
            };
            match method {
                "get" => return Ok(MacroValue::Array(entries.clone())),
                "has" => return Ok(MacroValue::Bool(entries.read().iter().any(named))),
                "extract" => {
                    return Ok(MacroValue::array(
                        entries
                            .read()
                            .iter()
                            .filter(|e| named(e))
                            .cloned()
                            .collect(),
                    ));
                }
                "add" | "remove" => {
                    let name = _args
                        .first()
                        .and_then(MacroValue::as_string)
                        .ok_or_else(|| MacroError::TypeError {
                            message: format!("MetaAccess.{method} expects a name"),
                            location,
                        })?;
                    let mut updated = entries.read().as_ref().clone();
                    if method == "add" {
                        let Some(params @ MacroValue::Array(_)) = _args.get(1) else {
                            return Err(MacroError::TypeError {
                                message: "MetaAccess.add expects metadata parameters".into(),
                                location,
                            });
                        };
                        let position = _args
                            .get(2)
                            .cloned()
                            .unwrap_or(MacroValue::Position(location));
                        updated.push(MacroValue::object(ObjectFields::from([
                            ("name".into(), MacroValue::from_str(name)),
                            ("params".into(), params.clone()),
                            ("pos".into(), position),
                        ])));
                    } else {
                        updated.retain(|entry| {
                            entry
                                .as_object()
                                .and_then(|entry| entry.get("name").cloned())
                                .as_ref()
                                .and_then(MacroValue::as_string)
                                != Some(name)
                        });
                    }
                    let entries = MacroValue::array(updated);
                    if let Some(owner) = owner
                        && let Some(registry) = &self.class_registry
                    {
                        registry.set_metadata_overlay(owner, entries.clone());
                    }
                    object.write(|fields| fields.insert("__meta__".into(), entries));
                    return Ok(MacroValue::Null);
                }
                _ => {}
            }
        }
        if method == "get" && _args.is_empty() && !obj.contains_key("__type__") {
            return Ok(MacroValue::Object(object.clone()));
        }
        // A class value (`Ref<ClassType>` / `ClassType`) prints as its path.
        if method == "toString"
            && _args.is_empty()
            && let (Some(MacroValue::String(name)), Some(MacroValue::Array(pack))) =
                (obj.get("name"), obj.get("pack"))
        {
            let mut parts: Vec<String> =
                pack.read().iter().map(|p| p.to_display_string()).collect();
            parts.push(name.to_string());
            return Ok(MacroValue::String(Arc::from(parts.join(".").as_str())));
        }
        // A map held as an object: string keys.
        if !obj.contains_key("__type__") {
            let key = _args.first().map(|k| k.to_display_string());
            match (method, key) {
                ("get", Some(k)) => return Ok(obj.get(&k).cloned().unwrap_or(MacroValue::Null)),
                ("exists", Some(k)) => return Ok(MacroValue::Bool(obj.contains_key(&k))),
                ("keys", None) => {
                    return Ok(MacroValue::array(
                        obj.visible()
                            .map(|(k, _)| MacroValue::String(Arc::from(k.as_str())))
                            .collect(),
                    ));
                }
                ("iterator", None) => {
                    return Ok(MacroValue::array(
                        obj.visible().map(|(_, value)| value.clone()).collect(),
                    ));
                }
                _ => {}
            }
        }

        // Check __type__ for type-specific method dispatch
        let type_name = obj
            .get("__type__")
            .and_then(|v| v.as_string().map(|s| s.to_string()));

        if let Some(name) = type_name.as_deref()
            && let Some(result) = self.host_std_method(object, name, method, &_args, location)
        {
            return result;
        }
        match type_name.as_deref() {
            Some("EReg") => self.regexp_method(object, method, &_args, location),
            Some("StringBuf") => self.string_buffer_method(object, method, _args, location),
            Some("sys.io.ProcessOutput" | "sys.io.ProcessStdout") => match method {
                "readAll" | "readLine" => {
                    // Return the stored data as a string (Bytes → String via toString)
                    Ok(obj
                        .get("__data__")
                        .cloned()
                        .unwrap_or(MacroValue::String(Arc::from(""))))
                }
                "toString" => Ok(obj
                    .get("__data__")
                    .cloned()
                    .unwrap_or(MacroValue::String(Arc::from("")))),
                _ => Err(MacroError::UnsupportedOperation {
                    operation: format!("ProcessOutput.{}()", method),
                    location,
                }),
            },
            Some("sys.io.Process") => match method {
                "close" | "kill" => Ok(MacroValue::Null),
                "exitCode" => Ok(obj
                    .get("__exitCode__")
                    .cloned()
                    .unwrap_or(MacroValue::Int(0))),
                _ => Err(MacroError::UnsupportedOperation {
                    operation: format!("Process.{}()", method),
                    location,
                }),
            },
            _ => {
                if let Some(tn) = &type_name
                    && let Some(registry) = self.class_registry.clone()
                    && let Some(declared) = registry.find_instance_method(tn, method)
                {
                    return self.invoke_method(
                        declared,
                        _args.to_vec(),
                        Some(MacroValue::Object(object.clone())),
                        location,
                    );
                }
                Err(MacroError::UnsupportedOperation {
                    operation: format!("Object.{}()", method),
                    location,
                })
            }
        }
    }

    fn string_buffer_method(
        &mut self,
        obj: &Shared<ObjectFields>,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let data = obj
            .read()
            .get("__data__")
            .cloned()
            .unwrap_or(MacroValue::Null);
        let addition = match method {
            "toString" => return Ok(data),
            "get_length" => return self.field_access(&data, "length", location),
            "add" => self
                .try_static_call("std.Std", "string", &args, location)?
                .unwrap_or(MacroValue::Null)
                .to_display_string(),
            "addChar" => args
                .first()
                .and_then(MacroValue::as_int)
                .and_then(|code| u32::try_from(code).ok())
                .and_then(char::from_u32)
                .map_or_else(String::new, |character| character.to_string()),
            "addSub" => {
                let text = args.first().cloned().unwrap_or(MacroValue::Null);
                self.method_call(
                    &text,
                    "substr",
                    args.get(1..).unwrap_or_default().to_vec(),
                    location,
                )?
                .to_display_string()
            }
            _ => {
                return Err(MacroError::UnsupportedOperation {
                    operation: format!("StringBuf.{method}()"),
                    location,
                });
            }
        };
        let data = MacroValue::from_str(&format!("{}{addition}", data.to_display_string()));
        obj.write(|fields| fields.insert("__data__".into(), data));
        Ok(MacroValue::Null)
    }

    /// Construct a sys.io.Process — runs a real subprocess at compile time
    /// `new resolved_name(args)`, where `name` is the path as written.
    fn construct_named(
        &mut self,
        name: &str,
        resolved_name: String,
        arg_vals: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if resolved_name == "haxe.ds.Vector" {
            return Ok(MacroValue::Abstract(
                Arc::from("haxe.ds.Vector"),
                Arc::new(MacroValue::array(vec![
                    MacroValue::Null;
                    arg_vals
                        .first()
                        .and_then(MacroValue::as_int)
                        .unwrap_or(0)
                        .max(0)
                        as usize
                ])),
            ));
        }
        // Special handling for known types
        match resolved_name.as_str() {
            "Map"
            | "haxe.ds.Map"
            | "haxe.ds.StringMap"
            | "haxe.ds.IntMap"
            | "haxe.ds.ObjectMap"
            | "haxe.ds.EnumValueMap" => Ok(MacroValue::map(Vec::new())),
            "Array" => Ok(MacroValue::array(Vec::new())),
            // StringBuf is supplied by the macro host, independently of
            // the selected target's extern declaration or native body.
            "EReg" => self.new_regexp(
                arg_vals
                    .first()
                    .and_then(MacroValue::as_string)
                    .unwrap_or(""),
                arg_vals
                    .get(1)
                    .and_then(MacroValue::as_string)
                    .unwrap_or(""),
                location,
            ),
            "StringBuf" => Ok(MacroValue::object(ObjectFields::from([
                ("__type__".into(), MacroValue::from_str("StringBuf")),
                ("__data__".into(), MacroValue::from_str("")),
            ]))),
            "sys.io.Process" => self.construct_process(arg_vals, location),
            "sys.io.File" => self.construct_file(arg_vals, location),
            "Date" => self.new_date(&arg_vals, location),
            _ => {
                if self
                    .class_registry
                    .as_ref()
                    .and_then(|registry| registry.find_executable_class(&resolved_name))
                    .is_some_and(|class| class.abstract_decl.is_some())
                {
                    return self.construct_abstract(&resolved_name, arg_vals, location);
                }
                // Check cache first, then ClassRegistry for user-defined constructor
                let cached = if let Some(cached) = self.class_data_cache.get(resolved_name.as_str())
                {
                    Some(Arc::clone(cached))
                } else {
                    // Cache miss: extract from registry and cache
                    let data = self.class_registry.as_ref().and_then(|cr| {
                        cr.find_executable_class(&resolved_name).map(|ci| {
                            Arc::new(CachedClassData {
                                qualified_name: ci.qualified_name.clone(),
                                instance_vars: {
                                    let mut vars = Vec::new();
                                    let mut current = Some(ci);
                                    for _ in 0..128 {
                                        let Some(class) = current else {
                                            break;
                                        };
                                        vars.extend(class.instance_vars.iter().map(|field| {
                                            (field.name.clone(), field.init_expr.clone())
                                        }));
                                        current = cr.parent_class(class);
                                    }
                                    vars
                                },
                                constructor: ci
                                    .constructor
                                    .as_ref()
                                    .map(|c| (c.body.clone(), c.params.clone())),
                            })
                        })
                    });
                    if let Some(ref data) = data {
                        self.class_data_cache
                            .insert(resolved_name.to_string(), Arc::clone(data));
                    }
                    data
                };

                if let Some(cd) = cached {
                    return self.construct_from_registry_data(
                        &cd.qualified_name,
                        &cd.instance_vars,
                        cd.constructor.as_ref(),
                        arg_vals,
                        location,
                    );
                }

                // Generic object construction (no class found)
                let mut obj = ObjectFields::new();
                obj.insert("__type__".to_string(), MacroValue::String(Arc::from(name)));
                obj.insert("__args__".to_string(), MacroValue::array(arg_vals));
                Ok(MacroValue::object(obj))
            }
        }
    }

    fn construct_process(
        &self,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if super::parallel::refuse() {
            return Err(MacroError::TimeBudgetExceeded { location });
        }
        let output = self.host_process_output("sys.io.Process", &args, location)?;

        let stdout_str = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr_str = String::from_utf8_lossy(&output.stderr).to_string();
        let exit_code = output.status.code().unwrap_or(-1) as i64;

        // Build stdout pseudo-object (supports .readAll() / .toString())
        let mut stdout_obj = ObjectFields::new();
        stdout_obj.insert(
            "__type__".to_string(),
            MacroValue::String(Arc::from("sys.io.ProcessStdout")),
        );
        stdout_obj.insert(
            "__data__".to_string(),
            MacroValue::String(Arc::from(stdout_str.as_str())),
        );

        // Build stderr pseudo-object
        let mut stderr_obj = ObjectFields::new();
        stderr_obj.insert(
            "__type__".to_string(),
            MacroValue::String(Arc::from("sys.io.ProcessOutput")),
        );
        stderr_obj.insert(
            "__data__".to_string(),
            MacroValue::String(Arc::from(stderr_str.as_str())),
        );

        // Build Process object
        let mut proc_obj = ObjectFields::new();
        proc_obj.insert(
            "__type__".to_string(),
            MacroValue::String(Arc::from("sys.io.Process")),
        );
        proc_obj.insert("stdout".to_string(), MacroValue::object(stdout_obj));
        proc_obj.insert("stderr".to_string(), MacroValue::object(stderr_obj));
        proc_obj.insert("__exitCode__".to_string(), MacroValue::Int(exit_code));

        Ok(MacroValue::object(proc_obj))
    }

    /// Construct a sys.io.File — compile-time file I/O
    fn construct_file(
        &self,
        _args: Vec<MacroValue>,
        _location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // File construction is typically done via static methods (File.getContent)
        let mut obj = ObjectFields::new();
        obj.insert(
            "__type__".to_string(),
            MacroValue::String(Arc::from("sys.io.File")),
        );
        Ok(MacroValue::object(obj))
    }

    /// A class method's argument, or the parameter's default when it is
    /// omitted or null.
    fn param_value(
        &mut self,
        param: &parser::FunctionParam,
        arg: Option<&MacroValue>,
    ) -> MacroValue {
        match (arg, &param.default_value) {
            (Some(MacroValue::Null) | None, Some(default)) => {
                self.eval_expr(default).unwrap_or(MacroValue::Null)
            }
            (arg, _) => arg.cloned().unwrap_or(MacroValue::Null),
        }
    }

    /// Construct an object from pre-extracted ClassRegistry data.
    /// Takes cloned data to avoid borrow conflicts with &mut self.
    fn construct_from_registry_data(
        &mut self,
        qualified_name: &str,
        instance_vars: &[(String, Option<Arc<Expr>>)],
        constructor: Option<&(Arc<Expr>, Vec<parser::FunctionParam>)>,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let context = self
            .class_registry
            .as_ref()
            .and_then(|registry| registry.find_executable_class(qualified_name))
            .map(|class| (class.imports.clone(), Arc::from(class.source_file.as_str())));
        let previous = context.map(|(imports, source)| {
            (
                std::mem::replace(&mut self.import_map, imports.clone()),
                self.source_file.replace(source),
            )
        });
        self.macro_class_stack.push(Arc::from(qualified_name));
        let result =
            self.construct_unscoped(qualified_name, instance_vars, constructor, args, location);
        self.macro_class_stack.pop();
        if let Some((imports, source)) = previous {
            self.import_map = imports;
            self.source_file = source;
        }
        result
    }

    fn construct_unscoped(
        &mut self,
        qualified_name: &str,
        instance_vars: &[(String, Option<Arc<Expr>>)],
        constructor: Option<&(Arc<Expr>, Vec<parser::FunctionParam>)>,
        args: Vec<MacroValue>,
        _location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // Create the object with __type__ and instance var defaults
        let mut obj = ObjectFields::new();
        obj.set("__type__", MacroValue::String(Arc::from(qualified_name)));

        // Initialize instance vars with their default init expressions
        for (name, init_expr) in instance_vars {
            let val = if let Some(init) = init_expr {
                self.eval_expr(init).unwrap_or(MacroValue::Null)
            } else {
                MacroValue::Null
            };
            obj.set(name, val);
        }

        // If there's a constructor, run it with `this` bound to the object
        if let Some((ctor_body, ctor_params)) = constructor {
            let ctor_body = ctor_body.clone();
            let ctor_params = ctor_params.clone();

            self.env.push_scope();
            self.env.define("this", MacroValue::object(obj.clone()));

            let captures = self
                .env
                .capture_used(&std::collections::BTreeSet::from(["this".to_string()]));
            let constructor = MacroFunction {
                name: format!("{qualified_name}.new"),
                params: ctor_params
                    .iter()
                    .map(MacroParam::from_function_param)
                    .collect(),
                body: ctor_body,
                captures,
                context: Some(self.function_context()),
                return_type: None,
                static_target: None,
                owner: super::parallel::owner(),
            };
            let result = self.call_function(&Arc::new(constructor), args, _location);
            match result {
                Ok(_) | Err(MacroError::Return { .. }) => {}
                Err(e) => {
                    self.env.pop_scope();
                    return Err(e);
                }
            }

            // Extract the (potentially mutated) `this` from the environment
            let final_obj = self.env.get("this").unwrap_or(MacroValue::object(obj));
            self.env.pop_scope();
            Ok(final_obj)
        } else {
            Ok(MacroValue::object(obj))
        }
    }

    /// `object.method` read as a value: the method closed over its instance.
    fn bound_method(&self, object: &Shared<ObjectFields>, name: &str) -> Option<MacroValue> {
        let owner = object.read().get("__type__")?.as_string()?.to_string();
        let registry = self.class_registry.as_ref()?;
        let method = registry.find_instance_method(&owner, name)?;
        let context = registry.find_executable_class(&method.owner).map(|class| {
            super::value::MacroFunctionContext {
                imports: class.imports.clone(),
                source_file: Some(Arc::from(class.source_file.as_str())),
                owner: Some(Arc::from(class.qualified_name.as_str())),
            }
        });
        Some(MacroValue::Function(Arc::new(MacroFunction {
            name: format!("{}.{name}", method.owner),
            params: method
                .params
                .iter()
                .map(MacroParam::from_function_param)
                .collect(),
            body: method.body.clone(),
            captures: BTreeMap::from([(
                "this".to_string(),
                Arc::new(std::sync::Mutex::new(MacroValue::Object(object.clone()))),
            )]),
            context,
            return_type: method.return_type.clone(),
            static_target: None,
            owner: super::parallel::owner(),
        })))
    }

    /// Access a field on a value
    fn field_access(
        &self,
        base: &MacroValue,
        field: &str,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if let MacroValue::Abstract(_, inner) = base {
            return self.field_access(inner, field, location);
        }
        // AST-introspection fields on `Expr` values (`.expr`, `.pos`) must
        // be routed to the `MacroValue::Expr` arm below — they are how
        // build-macro / parse-macro code reads the variant tag and source
        // position of a reified `Expr`. If we unwrap first, an
        // `Expr(ExprKind::String("x"))` becomes a `MacroValue::String` and
        // `.expr` then errors with "String has no field 'expr'", which is
        // exactly the failure that broke `tink.Json.parse('{"x":1}')`'s
        // key extraction.
        //
        // For all other fields (e.g., `.length`), the unwrap is the right
        // call: it lets `s.length` work when `s` is an `Expr` wrapping a
        // string literal.
        let preserve_expr = matches!(field, "expr" | "pos");
        let unwrapped = if !preserve_expr && matches!(base, MacroValue::Expr(_)) {
            let u = ast_bridge::unwrap_expr_value(base);
            if matches!(u, MacroValue::Expr(_)) {
                None
            } else {
                Some(u)
            }
        } else {
            None
        };
        let base = unwrapped.as_ref().unwrap_or(base);
        match base {
            MacroValue::Object(map)
                if field == "length"
                    && map.read().get("__type__").and_then(MacroValue::as_string)
                        == Some("StringBuf") =>
            {
                self.field_access(
                    map.read().get("__data__").unwrap_or(&MacroValue::Null),
                    "length",
                    location,
                )
            }
            MacroValue::Object(map) => {
                if let Some(value) = map.with(|fields| fields.get(field).cloned()) {
                    return Ok(value);
                }
                Ok(self.bound_method(map, field).unwrap_or(MacroValue::Null))
            }
            MacroValue::Array(arr) => match field {
                "length" => Ok(MacroValue::Int(arr.read().len() as i64)),
                _ => Err(MacroError::TypeError {
                    message: format!("Array has no field '{}'", field),
                    location,
                }),
            },
            MacroValue::String(s) => match field {
                "length" => Ok(MacroValue::Int(self.characters.len(s) as i64)),
                "code" => s
                    .chars()
                    .next()
                    .map(|character| MacroValue::Int(character as i64))
                    .ok_or_else(|| MacroError::TypeError {
                        message: "String.code requires a character".into(),
                        location,
                    }),
                _ => Err(MacroError::TypeError {
                    message: format!("String has no field '{}'", field),
                    location,
                }),
            },
            MacroValue::Expr(expr) => {
                // Field access on reified expressions (e.g., expr.expr, expr.pos)
                let expr = expr.read();
                match field {
                    "pos" => {
                        let position = if expr.span.start >= super::errors::NAMED_FILE_SPAN {
                            span_to_location(expr.span)
                        } else {
                            self.ctx_ref()
                                .and_then(|context| {
                                    super::context_api::named_file(context.call_position.file_id)
                                })
                                .map_or_else(
                                    || span_to_location(expr.span),
                                    |(file, _)| {
                                        super::context_api::source_position(&file, expr.span)
                                    },
                                )
                        };
                        Ok(MacroValue::Position(position))
                    }
                    "expr" => {
                        // Return the ExprDef as an enum-like value
                        Ok(ast_bridge::expr_kind_to_value(&expr.kind, expr.span))
                    }
                    _ => Err(MacroError::TypeError {
                        message: format!("Expr has no field '{}'", field),
                        location,
                    }),
                }
            }
            _ => Err(MacroError::TypeError {
                message: format!("cannot access field '{}' on {}", field, base.type_name()),
                location,
            }),
        }
    }

    /// Access an array/map element by index
    fn index_access(
        &mut self,
        base: &MacroValue,
        index: &MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if let MacroValue::Abstract(owner, inner) = base {
            if let Some(method) = self.abstract_array_access(owner, index) {
                return self.invoke_abstract(
                    owner,
                    inner.as_ref().clone(),
                    &method,
                    vec![index.clone()],
                    location,
                );
            }
            return self.index_access(inner, index, location);
        }
        match (base, index) {
            (MacroValue::Array(arr), MacroValue::Int(i)) => {
                let idx = *i as usize;
                Ok(arr.read().get(idx).cloned().unwrap_or(MacroValue::Null))
            }
            (MacroValue::Object(map), MacroValue::String(key)) => {
                Ok(map.read().get(&**key).cloned().unwrap_or(MacroValue::Null))
            }
            (MacroValue::Object(map), other) => {
                let key = other.to_display_string();
                Ok(map.read().get(&key).cloned().unwrap_or(MacroValue::Null))
            }
            (MacroValue::Map(entries), key) => Ok(MacroValue::map_get(&entries.read(), key)),
            (MacroValue::String(s), MacroValue::Int(i)) => {
                let idx = *i as usize;
                Ok(MacroValue::String(Arc::from(
                    s.chars()
                        .nth(idx)
                        .map(|c| c.to_string())
                        .unwrap_or_default()
                        .as_str(),
                )))
            }
            _ => Err(MacroError::TypeError {
                message: format!(
                    "cannot index {} with {}",
                    base.type_name(),
                    index.type_name()
                ),
                location,
            }),
        }
    }

    /// Apply a unary operator
    fn apply_unary_op(
        &self,
        op: &UnaryOp,
        val: &MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        match op {
            UnaryOp::Not => Ok(MacroValue::Bool(!val.is_truthy())),
            UnaryOp::Neg => match val {
                MacroValue::Int(i) => Ok(MacroValue::Int(-i)),
                MacroValue::Float(f) => Ok(MacroValue::Float(-f)),
                _ => Err(MacroError::TypeError {
                    message: format!("cannot negate {}", val.type_name()),
                    location,
                }),
            },
            UnaryOp::BitNot => match val {
                MacroValue::Int(i) => Ok(MacroValue::Int(!i)),
                _ => Err(MacroError::TypeError {
                    message: format!("cannot bit-not {}", val.type_name()),
                    location,
                }),
            },
            UnaryOp::PostNot => Err(MacroError::TypeError {
                message: format!("cannot apply postfix `!` to {}", val.type_name()),
                location,
            }),
            UnaryOp::PreIncr | UnaryOp::PostIncr | UnaryOp::PreDecr | UnaryOp::PostDecr => {
                // Inc/dec are handled by `eval_inc_dec` in the caller because
                // they need lvalue write-back; they should never flow through
                // this helper. If we see one here it indicates a routing bug.
                Err(MacroError::TypeError {
                    message: format!(
                        "internal: apply_unary_op called with inc/dec {:?}; \
                         should be routed through eval_inc_dec",
                        op
                    ),
                    location,
                })
            }
        }
    }

    /// Evaluate a pre/post inc/dec expression with lvalue write-back.
    ///
    /// Haxe semantics: PostIncr returns the original value, PreIncr returns
    /// the new value (same for Decr). `Int` stays `Int`, `Float` stays `Float`
    /// — no promotion.
    ///
    /// The three target shapes mirror `eval_assignment`:
    /// - `Ident` — read, update, `env.set`.
    /// - `Field` — fast path via `mutate_object_field`, fallback on the
    ///   evaluated base value.
    /// - `Index` — written in place, mirroring the `Assign` path.
    fn eval_inc_dec(
        &mut self,
        op: &UnaryOp,
        target: &Expr,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let is_incr = matches!(op, UnaryOp::PreIncr | UnaryOp::PostIncr);
        let is_pre = matches!(op, UnaryOp::PreIncr | UnaryOp::PreDecr);

        let add_one = |val: &MacroValue| -> Result<MacroValue, MacroError> {
            match val {
                MacroValue::Int(i) => Ok(MacroValue::Int(if is_incr { i + 1 } else { i - 1 })),
                MacroValue::Float(f) => {
                    Ok(MacroValue::Float(if is_incr { f + 1.0 } else { f - 1.0 }))
                }
                _ => Err(MacroError::TypeError {
                    message: format!(
                        "cannot {} {}",
                        if is_incr { "increment" } else { "decrement" },
                        val.type_name()
                    ),
                    location,
                }),
            }
        };

        match &target.kind {
            ExprKind::Ident(name) => {
                if !self.env.contains(name)
                    && let Some(MacroValue::Object(this)) = self.env.get("this")
                    && let Some(old) = this.read().get(name)
                {
                    let new = add_one(old)?;
                    self.mutate_object_field("this", name, new.clone());
                    return Ok(if is_pre { new } else { old.clone() });
                }
                let old = match self.env.get(name) {
                    Some(v) => v,
                    None => self.read_class_static(None, name)?.ok_or_else(|| {
                        MacroError::UndefinedVariable {
                            name: name.clone(),
                            location,
                        }
                    })?,
                };
                let new = add_one(&old)?;
                if !self.env.set(name, new.clone()) && !self.write_class_static(name, new.clone()) {
                    self.env.define(name, new.clone());
                }
                Ok(if is_pre { new } else { old })
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                // Read the current field value through a normal field access.
                let base_val = self.eval_expr(base)?;
                let old = self.field_access(&base_val, field, location)?;
                let new = add_one(&old)?;
                // Write back — reuse eval_assignment's field path by going
                // through the fast/fallback machinery.
                let base_var_name = match &base.kind {
                    ExprKind::This => Some("this"),
                    ExprKind::Ident(n) => Some(n.as_str()),
                    _ => None,
                };
                if let Some(var_name) = base_var_name {
                    if self.mutate_object_field(var_name, field, new.clone()) {
                        return Ok(if is_pre { new } else { old });
                    }
                }
                if let MacroValue::Object(fields) = base_val.underlying() {
                    fields.write(|fields| fields.insert(field.clone(), new.clone()));
                    Ok(if is_pre { new } else { old })
                } else {
                    Err(MacroError::TypeError {
                        message: format!(
                            "cannot {} field '{}' on {}",
                            if is_incr { "increment" } else { "decrement" },
                            field,
                            base_val.type_name()
                        ),
                        location,
                    })
                }
            }
            ExprKind::Index { expr: base, index } => {
                let base_val = self.eval_expr(base)?;
                let idx = self.eval_expr(index)?;
                let old = self.index_access(&base_val, &idx, location)?;
                let new = add_one(&old)?;
                match (base_val.underlying(), &idx) {
                    (MacroValue::Array(values), MacroValue::Int(i)) => {
                        let i = *i as usize;
                        values.write(|values| {
                            if i < values.len() {
                                values[i] = new.clone();
                            }
                        });
                        Ok(if is_pre { new } else { old })
                    }
                    (MacroValue::Object(fields), _) => {
                        let key = idx.to_display_string();
                        fields.write(|fields| fields.insert(key, new.clone()));
                        Ok(if is_pre { new } else { old })
                    }
                    _ => Err(MacroError::TypeError {
                        message: format!(
                            "cannot {} indexed element on {}",
                            if is_incr { "increment" } else { "decrement" },
                            base_val.type_name()
                        ),
                        location,
                    }),
                }
            }
            _ => Err(MacroError::TypeError {
                message: "inc/dec target must be a variable, field access, or indexed element"
                    .to_string(),
                location,
            }),
        }
    }

    fn has_method(&self, value: &MacroValue, name: &str) -> bool {
        let MacroValue::Object(object) = value else {
            return false;
        };
        if matches!(
            object
                .read()
                .get("__type__")
                .and_then(MacroValue::as_string),
            Some("haxe.iterators.ArrayIterator" | "IntIterator")
        ) && matches!(name, "hasNext" | "next")
        {
            return true;
        }
        matches!(object.read().get(name), Some(MacroValue::Function(_)))
            || object
                .read()
                .get("__type__")
                .and_then(MacroValue::as_string)
                .is_some_and(|class| {
                    self.class_registry.as_ref().is_some_and(|registry| {
                        registry.find_instance_method(class, name).is_some()
                    })
                })
    }

    /// Iterate protocol objects lazily, keeping their mutable receiver alive.
    fn visit_iterable(
        &mut self,
        value: MacroValue,
        location: SourceLocation,
        visit: &mut dyn FnMut(&mut Self, MacroValue) -> Result<(), MacroError>,
    ) -> Result<(), MacroError> {
        if self.has_method(&value, "hasNext") && self.has_method(&value, "next") {
            self.env.push_scope();
            self.env.define("\0iterator", value);
            let result = (|| {
                loop {
                    if super::budget::exhausted() {
                        return Err(MacroError::TimeBudgetExceeded { location });
                    }
                    let current = self.env.get("\0iterator").unwrap();
                    if !self
                        .method_call(&current, "hasNext", Vec::new(), location)?
                        .is_truthy()
                    {
                        return Ok(());
                    }
                    let current = self.env.get("\0iterator").unwrap();
                    let item = self.method_call(&current, "next", Vec::new(), location)?;
                    visit(self, item)?;
                }
            })();
            self.env.pop_scope();
            return result;
        }
        if self.has_method(&value, "iterator") {
            let iterator = self.method_call(&value, "iterator", Vec::new(), location)?;
            if !matches!(iterator, MacroValue::Array(_) | MacroValue::Map(_))
                && !(self.has_method(&iterator, "hasNext") && self.has_method(&iterator, "next"))
            {
                return Err(MacroError::TypeError {
                    message: "iterator() must return an object with hasNext() and next()".into(),
                    location,
                });
            }
            return self.visit_iterable(iterator, location, visit);
        }
        // An array is read as the loop advances, so elements pushed by the
        // body are visited, as in Haxe.
        if let MacroValue::Array(array) = value.underlying() {
            let array = array.clone();
            let mut index = 0;
            loop {
                if super::budget::exhausted() {
                    return Err(MacroError::TimeBudgetExceeded { location });
                }
                let Some(item) = array.read().get(index).cloned() else {
                    return Ok(());
                };
                index += 1;
                visit(self, item)?;
            }
        }
        for item in self.get_iterable(&value, location)? {
            if super::budget::exhausted() {
                return Err(MacroError::TimeBudgetExceeded { location });
            }
            visit(self, item)?;
        }
        Ok(())
    }

    /// Get an iterable sequence from a value
    fn get_iterable(
        &mut self,
        value: &MacroValue,
        location: SourceLocation,
    ) -> Result<Vec<MacroValue>, MacroError> {
        if (self.has_method(value, "hasNext") && self.has_method(value, "next"))
            || self.has_method(value, "iterator")
        {
            let mut values = Vec::new();
            self.visit_iterable(value.clone(), location, &mut |_, value| {
                values.push(value);
                Ok(())
            })?;
            return Ok(values);
        }
        match value {
            MacroValue::Array(arr) => Ok(arr.read().as_ref().clone()),
            // `using StringTools`: a string iterates its character codes.
            MacroValue::String(text) => Ok((0..self.characters.len(text))
                .filter_map(|index| self.characters.at(text, index))
                .map(|character| MacroValue::Int(character as i64))
                .collect()),
            MacroValue::Map(entries) => Ok(entries
                .read()
                .iter()
                .map(|(_, value)| value.clone())
                .collect()),
            MacroValue::Object(map) => {
                // Iterate over keys
                Ok(map
                    .read()
                    .visible()
                    .map(|(k, _)| MacroValue::String(Arc::from(k.as_str())))
                    .collect())
            }
            _ => Err(MacroError::TypeError {
                message: format!("cannot iterate over {}", value.type_name()),
                location,
            }),
        }
    }

    /// Whether a function literal naming `free` reaches a field or method of
    /// the running instance by a bare name, so it must keep `this`.
    fn captures_implicit_receiver(&self, free: &std::collections::BTreeSet<String>) -> bool {
        let Some(this) = self.env.get("this") else {
            return false;
        };
        free.iter().any(|name| {
            !self.env.contains(name)
                && (this
                    .as_object()
                    .is_some_and(|object| object.contains_key(name))
                    || self.macro_class_stack.last().is_some_and(|owner| {
                        self.class_registry
                            .as_ref()
                            .and_then(|registry| registry.find_instance_method(owner, name))
                            .is_some()
                    }))
        })
    }

    fn resolve_name_splice(&mut self, name: String) -> Result<String, MacroError> {
        let Some(code) = name
            .strip_prefix("$i{")
            .and_then(|name| name.strip_suffix('}'))
        else {
            return Ok(name);
        };
        let source = format!("class __Name {{static function name() return {code};}}");
        let parsed = parser::parse_haxe_file("<name>", &source, false).map_err(|message| {
            MacroError::TypeError {
                message,
                location: SourceLocation::unknown(),
            }
        })?;
        let parser::TypeDeclaration::Class(class) = &parsed.declarations[0] else {
            unreachable!()
        };
        let parser::ClassFieldKind::Function(function) = &class.fields[0].kind else {
            unreachable!()
        };
        let ExprKind::Return(Some(expr)) = &function.body.as_ref().unwrap().kind else {
            unreachable!()
        };
        let value = self.eval_expr(expr)?;
        value
            .as_string()
            .map(str::to_string)
            .ok_or_else(|| MacroError::TypeError {
                message: "identifier splice requires String".into(),
                location: SourceLocation::unknown(),
            })
    }

    fn reify_expression(&mut self, expr: Expr) -> Result<MacroValue, MacroError> {
        // Nested helper quotes must not overwrite the outer quote's splice temporaries.
        self.env.push_scope();
        let result = self
            .pre_eval_dollar_args(expr)
            .and_then(|prepared| ReificationEngine::reify_expr(&prepared, &self.env));
        self.env.pop_scope();
        result
    }

    /// Evaluate complex splice payloads before the environment-only reifier runs.
    fn pre_eval_dollar_args(&mut self, expr: Expr) -> Result<Expr, MacroError> {
        fn is_simple(e: &Expr) -> bool {
            matches!(
                e.kind,
                ExprKind::Ident(_)
                    | ExprKind::Int(_)
                    | ExprKind::Float(_)
                    | ExprKind::String(_)
                    | ExprKind::Bool(_)
                    | ExprKind::Null
            )
        }
        fn walk(
            interp: &mut MacroInterpreter,
            mut e: Expr,
            counter: &mut usize,
        ) -> Result<Expr, MacroError> {
            if let ExprKind::Meta { meta, .. } = &mut e.kind
                && meta.name.trim_start_matches(':') == "pos"
                && let Some(expr) = meta.params.first_mut()
            {
                let value = interp.eval_expr(expr)?;
                *counter += 1;
                let name = format!("__position_{}", counter);
                interp.env.define(&name, value);
                expr.kind = ExprKind::Ident(name);
            }
            if let ExprKind::DollarIdent {
                arg: Some(arg_expr),
                ..
            } = &mut e.kind
            {
                // A name that is not a local (a class static) needs the full
                // evaluator, like any complex payload.
                let unbound_name =
                    matches!(&arg_expr.kind, ExprKind::Ident(n) if interp.env.get(n).is_none());
                if !is_simple(arg_expr) || unbound_name {
                    let value = interp.eval_expr(arg_expr)?;
                    *counter += 1;
                    let name = format!("__dollar_val_{}", counter);
                    interp.env.define(&name, value);
                    let span = arg_expr.span;
                    **arg_expr = Expr {
                        kind: ExprKind::Ident(name),
                        span,
                    };
                }
                return Ok(e);
            }
            // Nested `macro` quotes keep their own dollar scopes; do not
            // reach inside them.
            if matches!(e.kind, ExprKind::Macro(_) | ExprKind::Reify(_)) {
                return Ok(e);
            }
            e.kind = match e.kind {
                ExprKind::Function(mut func) => {
                    func.body = func
                        .body
                        .map(|body| {
                            walk(interp, parser::unshare(body), counter).map(std::sync::Arc::new)
                        })
                        .transpose()?;
                    for param in &mut func.params {
                        param.default_value = param
                            .default_value
                            .take()
                            .map(|e| walk(interp, *e, counter).map(Box::new))
                            .transpose()?;
                    }
                    ExprKind::Function(func)
                }
                ExprKind::Arrow { params, expr } => ExprKind::Arrow {
                    params,
                    expr: Box::new(walk(interp, *expr, counter)?),
                },
                ExprKind::Return(inner) => ExprKind::Return(
                    inner
                        .map(|e| walk(interp, *e, counter).map(Box::new))
                        .transpose()?,
                ),
                ExprKind::Var {
                    name,
                    type_hint,
                    expr,
                    attrs,
                } => ExprKind::Var {
                    name,
                    type_hint,
                    expr: expr
                        .map(|e| walk(interp, *e, counter).map(Box::new))
                        .transpose()?,
                    attrs,
                },
                ExprKind::Final {
                    name,
                    type_hint,
                    expr,
                    attrs,
                } => ExprKind::Final {
                    name,
                    type_hint,
                    expr: expr
                        .map(|e| walk(interp, *e, counter).map(Box::new))
                        .transpose()?,
                    attrs,
                },
                ExprKind::New {
                    type_path,
                    params,
                    args,
                } => ExprKind::New {
                    type_path,
                    params,
                    args: args
                        .into_iter()
                        .map(|arg| walk(interp, arg, counter))
                        .collect::<Result<Vec<_>, _>>()?,
                },
                ExprKind::Call { expr, args } => ExprKind::Call {
                    expr: Box::new(walk(interp, *expr, counter)?),
                    args: args
                        .into_iter()
                        .map(|a| walk(interp, a, counter))
                        .collect::<Result<Vec<_>, _>>()?,
                },
                ExprKind::Field {
                    expr,
                    field,
                    is_optional,
                } => ExprKind::Field {
                    expr: Box::new(walk(interp, *expr, counter)?),
                    field,
                    is_optional,
                },
                ExprKind::Binary { left, op, right } => ExprKind::Binary {
                    left: Box::new(walk(interp, *left, counter)?),
                    op,
                    right: Box::new(walk(interp, *right, counter)?),
                },
                ExprKind::Assign { left, op, right } => ExprKind::Assign {
                    left: Box::new(walk(interp, *left, counter)?),
                    op,
                    right: Box::new(walk(interp, *right, counter)?),
                },
                ExprKind::Index { expr, index } => ExprKind::Index {
                    expr: Box::new(walk(interp, *expr, counter)?),
                    index: Box::new(walk(interp, *index, counter)?),
                },
                ExprKind::Unary { op, expr } => ExprKind::Unary {
                    op,
                    expr: Box::new(walk(interp, *expr, counter)?),
                },
                ExprKind::If {
                    cond,
                    then_branch,
                    else_branch,
                } => ExprKind::If {
                    cond: Box::new(walk(interp, *cond, counter)?),
                    then_branch: Box::new(walk(interp, *then_branch, counter)?),
                    else_branch: else_branch
                        .map(|branch| walk(interp, *branch, counter).map(Box::new))
                        .transpose()?,
                },
                ExprKind::Ternary {
                    cond,
                    then_expr,
                    else_expr,
                } => ExprKind::Ternary {
                    cond: Box::new(walk(interp, *cond, counter)?),
                    then_expr: Box::new(walk(interp, *then_expr, counter)?),
                    else_expr: Box::new(walk(interp, *else_expr, counter)?),
                },
                ExprKind::For {
                    var,
                    key_var,
                    iter,
                    body,
                } => ExprKind::For {
                    var,
                    key_var,
                    iter: Box::new(walk(interp, *iter, counter)?),
                    body: Box::new(walk(interp, *body, counter)?),
                },
                ExprKind::While { cond, body } => ExprKind::While {
                    cond: Box::new(walk(interp, *cond, counter)?),
                    body: Box::new(walk(interp, *body, counter)?),
                },
                ExprKind::Cast { expr, type_hint } => ExprKind::Cast {
                    expr: Box::new(walk(interp, *expr, counter)?),
                    type_hint,
                },
                ExprKind::TypeCheck { expr, type_hint } => ExprKind::TypeCheck {
                    expr: Box::new(walk(interp, *expr, counter)?),
                    type_hint,
                },
                ExprKind::Meta { mut meta, expr } => {
                    meta.params = meta
                        .params
                        .into_iter()
                        .map(|param| walk(interp, param, counter))
                        .collect::<Result<_, _>>()?;
                    ExprKind::Meta {
                        meta,
                        expr: Box::new(walk(interp, *expr, counter)?),
                    }
                }
                ExprKind::Throw(inner) => ExprKind::Throw(Box::new(walk(interp, *inner, counter)?)),
                ExprKind::Untyped(inner) => {
                    ExprKind::Untyped(Box::new(walk(interp, *inner, counter)?))
                }
                ExprKind::Paren(inner) => ExprKind::Paren(Box::new(walk(interp, *inner, counter)?)),
                ExprKind::Tuple(items) => ExprKind::Tuple(
                    items
                        .into_iter()
                        .map(|item| walk(interp, item, counter))
                        .collect::<Result<_, _>>()?,
                ),
                ExprKind::Block(elements) => ExprKind::Block(
                    elements
                        .into_iter()
                        .map(|el| match el {
                            parser::BlockElement::Expr(ex) => {
                                walk(interp, ex, counter).map(parser::BlockElement::Expr)
                            }
                            other => Ok(other),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                ExprKind::Array(items) => ExprKind::Array(
                    items
                        .into_iter()
                        .map(|a| walk(interp, a, counter))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                ExprKind::Object(fields) => ExprKind::Object(
                    fields
                        .into_iter()
                        .map(|mut field| {
                            field.expr = walk(interp, field.expr, counter)?;
                            Ok(field)
                        })
                        .collect::<Result<Vec<_>, MacroError>>()?,
                ),
                ExprKind::Switch {
                    expr: scrutinee,
                    cases,
                    default,
                } => ExprKind::Switch {
                    expr: Box::new(walk(interp, *scrutinee, counter)?),
                    cases: cases
                        .into_iter()
                        .map(|mut case| {
                            case.guard = case
                                .guard
                                .take()
                                .map(|guard| walk(interp, guard, counter))
                                .transpose()?;
                            case.body = walk(interp, case.body, counter)?;
                            Ok(case)
                        })
                        .collect::<Result<Vec<_>, MacroError>>()?,
                    default: default
                        .map(|default| walk(interp, *default, counter).map(Box::new))
                        .transpose()?,
                },
                ExprKind::Try {
                    expr: body,
                    catches,
                    finally_block,
                } => ExprKind::Try {
                    expr: Box::new(walk(interp, *body, counter)?),
                    catches: catches
                        .into_iter()
                        .map(|mut catch| {
                            catch.body = walk(interp, catch.body, counter)?;
                            Ok(catch)
                        })
                        .collect::<Result<Vec<_>, MacroError>>()?,
                    finally_block: finally_block
                        .map(|block| walk(interp, *block, counter).map(Box::new))
                        .transpose()?,
                },
                ExprKind::DoWhile { body, cond } => ExprKind::DoWhile {
                    body: Box::new(walk(interp, *body, counter)?),
                    cond: Box::new(walk(interp, *cond, counter)?),
                },
                ExprKind::Map(entries) => ExprKind::Map(
                    entries
                        .into_iter()
                        .map(|(key, value)| {
                            Ok((walk(interp, key, counter)?, walk(interp, value, counter)?))
                        })
                        .collect::<Result<Vec<_>, MacroError>>()?,
                ),
                ExprKind::Spread(inner) => {
                    ExprKind::Spread(Box::new(walk(interp, *inner, counter)?))
                }
                ExprKind::Inline(inner) => {
                    ExprKind::Inline(Box::new(walk(interp, *inner, counter)?))
                }
                ExprKind::StringInterpolation(parts) => ExprKind::StringInterpolation(
                    parts
                        .into_iter()
                        .map(|part| match part {
                            parser::StringPart::Interpolation(inner) => {
                                walk(interp, inner, counter).map(parser::StringPart::Interpolation)
                            }
                            literal => Ok(literal),
                        })
                        .collect::<Result<Vec<_>, MacroError>>()?,
                ),
                other => other,
            };
            Ok(e)
        }
        let mut counter = 0usize;
        walk(self, expr, &mut counter)
    }

    fn enum_value(
        &self,
        owner: &str,
        name: &str,
        mut args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        // A bare owner is haxe.macro's; a user enum arrives qualified.
        let canonical = if expr_enum_ctor(name).is_some() && !owner.contains('.') {
            format!("haxe.macro.{owner}")
        } else {
            owner.to_string()
        };
        let signature = self
            .class_registry
            .as_ref()
            .and_then(|registry| {
                let (_, arity) = registry.enum_constructor(Some(&canonical), name)?;
                Some((arity, registry.enum_constructor_required(&canonical, name)?))
            })
            .or_else(|| {
                (owner == "Constant" && matches!(name, "CString" | "CInt" | "CFloat"))
                    .then_some((2, 1))
            });
        if let Some((arity, required)) = signature {
            if args.len() < required || args.len() > arity {
                return Err(MacroError::ArgumentCountMismatch {
                    macro_name: format!("{owner}.{name}"),
                    expected: required,
                    found: args.len(),
                    location,
                });
            }
            args.resize(arity, MacroValue::Null);
        }
        Ok(MacroValue::Enum(
            Arc::from(owner),
            Arc::from(name),
            Arc::new(args),
        ))
    }

    fn match_pattern(
        &mut self,
        value: &MacroValue,
        pattern: &parser::Pattern,
    ) -> Result<bool, MacroError> {
        match pattern {
            parser::Pattern::Const(Expr {
                kind: ExprKind::Macro(pattern),
                ..
            }) => self.match_quoted_value(value, &MacroValue::expr(pattern.as_ref().clone())),

            parser::Pattern::Const(expr)
                if matches!(
                    expr.kind,
                    ExprKind::Binary {
                        op: BinaryOp::BitOr,
                        ..
                    }
                ) =>
            {
                self.match_pattern(value, &pattern_of_expr(expr))
            }

            // An object literal in a pattern matches field by field: a name
            // captures, a call is a constructor, anything else compares.
            parser::Pattern::Const(expr) if matches!(expr.kind, ExprKind::Object(_)) => {
                let ExprKind::Object(fields) = &expr.kind else {
                    unreachable!()
                };
                let Some(map) = self.object_view(value) else {
                    return Ok(false);
                };
                for f in fields {
                    let field = map.get(&f.name).cloned().unwrap_or(MacroValue::Null);
                    let sub = pattern_of_expr(&f.expr);
                    if !self.match_pattern(&field, &sub)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            parser::Pattern::Const(expr) => {
                let pattern_val = self.eval_expr(expr)?;
                Ok(value == &pattern_val)
            }
            // A haxe.macro no-argument constructor (`OpAdd`, `FArrow`) is a
            // constructor pattern, not a capture.
            parser::Pattern::Var(name) if expr_enum_value(name).is_some() => {
                Ok(matches!(value, MacroValue::Enum(_, variant, args)
                    if &**variant == name.as_str() && args.is_empty()))
            }
            parser::Pattern::Var(name) => {
                // A constructor of the switched value's own enum, before any
                // other type's constant or constructor of that name.
                if let MacroValue::Enum(owner, variant, payload) = value.underlying()
                    && self
                        .class_registry
                        .as_ref()
                        .and_then(|registry| registry.enum_constructor(Some(owner), name))
                        .is_some()
                {
                    return Ok(variant.as_ref() == name && payload.is_empty());
                }
                if let Some(owner) = self
                    .class_registry
                    .as_ref()
                    .and_then(|registry| registry.enum_constant_owner(name))
                    && let Some(constant) = self.read_class_static(Some(&owner), name)?
                {
                    return Ok(*value == constant);
                }
                if self.scoped_enum_constructor(name).is_some() {
                    return Ok(
                        matches!(value, MacroValue::Enum(_, variant, payload) if variant.as_ref() == name && payload.is_empty()),
                    );
                }
                // Variable pattern always matches, binding the value
                self.env.define(name, value.clone());
                Ok(true)
            }
            parser::Pattern::Underscore => Ok(true),
            parser::Pattern::Constructor { path, params } => {
                // `case FVar(t, _):` over a value like
                //   { kind: "FVar", type: <T>, expr: <E>, __args__: [<T>, <E>] }
                // We match the path's leaf name against the object's `kind`
                // tag and bind each pattern param against the same-index
                // entry of `__args__`.
                let ctor_name = &path.name;
                // A typed Type value presents as its haxe.macro.Type
                // constructor: project on demand and match structurally, the
                // same way the Enum arm below does.
                if let MacroValue::Type(id) = value {
                    let projected = self.ctx_mut().and_then(|ctx| ctx.project_type(*id));
                    let Some((variant, payload)) = projected else {
                        return Ok(false);
                    };
                    if variant != ctor_name.as_str() {
                        return Ok(false);
                    }
                    if params.len() > payload.len() {
                        return Ok(false);
                    }
                    for (sub_pat, sub_val) in params.iter().zip(payload.iter()) {
                        if !self.match_pattern(sub_val, sub_pat)? {
                            return Ok(false);
                        }
                    }
                    return Ok(true);
                }
                let obj = match value {
                    MacroValue::Object(map) => map,
                    MacroValue::Enum(_, variant, payload) => {
                        // Enum-shaped values (e.g. `EConst(CString(s))`
                        // produced by `expr_kind_to_value`) match by
                        // variant name + positional payload.
                        if &**variant != ctor_name.as_str() {
                            return Ok(false);
                        }
                        if params.len() > payload.len() {
                            return Ok(false);
                        }
                        for (sub_pat, sub_val) in params.iter().zip(payload.iter()) {
                            if !self.match_pattern(sub_val, sub_pat)? {
                                return Ok(false);
                            }
                        }
                        return Ok(true);
                    }
                    _ => return Ok(false),
                };
                // Verify the variant tag.
                match obj.read().get("kind") {
                    Some(MacroValue::String(s)) if &**s == ctor_name.as_str() => {}
                    _ => return Ok(false),
                }
                if ctor_name == "FFun" && params.len() == 1 {
                    return self.match_pattern(value, &params[0]);
                }
                // Pull positional args. If `__args__` is missing the kind
                // object was constructed without positional info — match
                // only if no params were expected.
                let args: Vec<MacroValue> = match obj.read().get("__args__") {
                    Some(MacroValue::Array(arr)) => arr.read().iter().cloned().collect(),
                    _ => Vec::new(),
                };
                if params.len() > args.len() {
                    return Ok(false);
                }
                for (sub_pat, sub_val) in params.iter().zip(args.iter()) {
                    if !self.match_pattern(sub_val, sub_pat)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            parser::Pattern::Or(alts) => {
                for alt in alts {
                    if self.match_pattern(value, alt)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            parser::Pattern::Null => Ok(matches!(value, MacroValue::Null)),
            parser::Pattern::Array(items) => match value {
                MacroValue::Array(arr) if arr.read().len() == items.len() => {
                    for (item, v) in items.iter().zip(arr.read().iter()) {
                        if !self.match_pattern(v, item)? {
                            return Ok(false);
                        }
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            parser::Pattern::ArrayRest { elements, rest } => match value {
                MacroValue::Array(arr) if arr.read().len() >= elements.len() => {
                    for (item, v) in elements.iter().zip(arr.read().iter()) {
                        if !self.match_pattern(v, item)? {
                            return Ok(false);
                        }
                    }
                    if let Some(name) = rest {
                        let tail = arr.read()[elements.len()..].to_vec();
                        self.env.define(name, MacroValue::array(tail));
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            parser::Pattern::Object { fields } => {
                let Some(map) = self.object_view(value) else {
                    return Ok(false);
                };
                for (name, sub) in fields {
                    let field = map.get(name).cloned().unwrap_or(MacroValue::Null);
                    if !self.match_pattern(&field, sub)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            parser::Pattern::Extractor { expr, value: sub } => {
                self.env.push_scope();
                self.env.define("_", value.clone());
                let extracted = self.eval_expr(expr);
                self.env.pop_scope();
                self.match_pattern(&extracted?, sub)
            }
            parser::Pattern::Bind { name, pattern } => {
                if self.match_pattern(value, pattern)? {
                    self.env.define(name, value.clone());
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            parser::Pattern::Type { var, .. } => {
                self.env.define(var, value.clone());
                Ok(true)
            }
        }
    }

    /// A failed comprehension guard emits nothing; an explicit null remains a value.
    fn eval_array_comprehension_body(
        &mut self,
        body: &Expr,
        out: &mut Vec<MacroValue>,
    ) -> Result<(), MacroError> {
        match &body.kind {
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if self.eval_expr(cond)?.is_truthy() {
                    self.eval_array_comprehension_body(then_branch, out)?;
                } else if let Some(otherwise) = else_branch {
                    self.eval_array_comprehension_body(otherwise, out)?;
                }
            }
            ExprKind::Paren(inner) => self.eval_array_comprehension_body(inner, out)?,
            ExprKind::Block(elements) => {
                self.env.push_scope();
                let result = (|| {
                    if let Some((last, prefix)) = elements.split_last() {
                        for element in prefix {
                            if let parser::BlockElement::Expr(expr) = element {
                                self.eval_expr(expr)?;
                            }
                        }
                        if let parser::BlockElement::Expr(expr) = last {
                            self.eval_array_comprehension_body(expr, out)?;
                        }
                    }
                    Ok(())
                })();
                self.env.pop_scope();
                result?;
            }
            ExprKind::For {
                var,
                key_var,
                iter,
                body: nested,
            } => {
                let part = parser::ComprehensionFor {
                    var: var.clone(),
                    key_var: key_var.clone(),
                    iter: *iter.clone(),
                    span: body.span,
                };
                self.eval_comprehension(&[part], &mut |slf| {
                    slf.eval_array_comprehension_body(nested, out)
                })?;
            }
            _ => out.push(self.eval_expr(body)?),
        }
        Ok(())
    }

    /// Run `each` once per combination the comprehension's `for` parts yield,
    /// with their variables bound.
    fn eval_comprehension(
        &mut self,
        parts: &[parser::ComprehensionFor],
        each: &mut dyn FnMut(&mut Self) -> Result<(), MacroError>,
    ) -> Result<(), MacroError> {
        let Some((first, rest)) = parts.split_first() else {
            return each(self);
        };
        let iterable = self.eval_expr(&first.iter)?;
        let location = span_to_location(first.span);
        let pairs: Vec<(Option<MacroValue>, MacroValue)> = match (&first.key_var, &iterable) {
            (Some(_), MacroValue::Map(entries)) => entries
                .read()
                .iter()
                .map(|(key, value)| (Some(key.clone()), value.clone()))
                .collect(),
            (Some(_), MacroValue::Object(map)) => map
                .read()
                .visible()
                .map(|(k, v)| (Some(MacroValue::String(Arc::from(k.as_str()))), v.clone()))
                .collect(),
            (Some(_), MacroValue::Array(arr)) => arr
                .read()
                .iter()
                .enumerate()
                .map(|(i, v)| (Some(MacroValue::Int(i as i64)), v.clone()))
                .collect(),
            _ => self
                .get_iterable(&iterable, location)?
                .into_iter()
                .map(|v| (None, v))
                .collect(),
        };
        for (key, item) in pairs {
            self.env.push_scope();
            if let (Some(k), Some(key_var)) = (key, &first.key_var) {
                self.env.define(key_var, k);
            }
            self.env.define(&first.var, item);
            let result = self.eval_comprehension(rest, each);
            self.env.pop_scope();
            result?;
        }
        Ok(())
    }
}

/// An expression value: a reified Expr, or an `{expr: ExprDef, pos}` object.
fn is_expr_value(v: &MacroValue) -> bool {
    match v {
        MacroValue::Expr(_) => true,
        MacroValue::Object(m) => {
            matches!(m.read().get("expr"), Some(MacroValue::Enum(e, _, _)) if &**e == "ExprDef")
        }
        _ => false,
    }
}

/// `Context.getLocalImports()`: each import as an ImportExpr, the latest
/// first, the way Haxe lists them.
fn local_imports_value(imports: &[parser::Import]) -> MacroValue {
    let entries = imports
        .iter()
        .rev()
        .map(|import| {
            let mode = match &import.mode {
                parser::ImportMode::Alias(alias) => MacroValue::Enum(
                    Arc::from("ImportMode"),
                    Arc::from("IAsName"),
                    Arc::new(vec![MacroValue::String(Arc::from(alias.as_str()))]),
                ),
                parser::ImportMode::Wildcard | parser::ImportMode::WildcardWithExclusions(_) => {
                    MacroValue::Enum(
                        Arc::from("ImportMode"),
                        Arc::from("IAll"),
                        Arc::new(Vec::new()),
                    )
                }
                parser::ImportMode::Normal | parser::ImportMode::Field(_) => MacroValue::Enum(
                    Arc::from("ImportMode"),
                    Arc::from("INormal"),
                    Arc::new(Vec::new()),
                ),
            };
            let mut segments = import.path.clone();
            if let parser::ImportMode::Field(field) = &import.mode {
                segments.push(field.clone());
            }
            let path = segments
                .iter()
                .map(|name| {
                    let mut part = ObjectFields::new();
                    part.insert(
                        "name".to_string(),
                        MacroValue::String(Arc::from(name.as_str())),
                    );
                    part.insert(
                        "pos".to_string(),
                        MacroValue::Position(span_to_location(import.span)),
                    );
                    MacroValue::object(part)
                })
                .collect();
            let mut entry = ObjectFields::new();
            entry.insert("path".to_string(), MacroValue::array(path));
            entry.insert("mode".to_string(), mode);
            MacroValue::object(entry)
        })
        .collect();
    MacroValue::array(entries)
}

/// Whether a callee's base names one of haxe.macro's value enums, however it
/// is spelled -- bare, or through the full `haxe.macro.Expr.ExprDef` path.
fn path_ends_with_expr_enum(base: &Expr) -> bool {
    let name = match &base.kind {
        ExprKind::Ident(b) => b,
        ExprKind::Field { field, .. } => field,
        _ => return false,
    };
    matches!(
        name.as_str(),
        "ExprDef"
            | "Constant"
            | "Type"
            | "Binop"
            | "Unop"
            | "FunctionKind"
            | "EFieldKind"
            | "StringLiteralKind"
            | "QuoteStatus"
            | "TypeParam"
            | "TypeDefKind"
            | "Access"
            | "FieldType"
            | "ComplexType"
    )
}

/// The haxe.macro constructors a macro can build with arguments, as
/// (enum, variant). `expr_adt` turns every ExprDef among them back into
/// syntax.
/// The constructors of `haxe.macro.Type`, in declaration order.
const TYPE_CONSTRUCTORS: [&str; 9] = [
    "TMono",
    "TEnum",
    "TInst",
    "TType",
    "TFun",
    "TAnonymous",
    "TDynamic",
    "TLazy",
    "TAbstract",
];

/// The `haxe.macro.TypeTools` functions a `Type` receiver forwards to the host.
fn is_type_tools_forward(method: &str) -> bool {
    matches!(
        method,
        "follow"
            | "followWithAbstracts"
            | "applyTypeParameters"
            | "map"
            | "toString"
            | "toComplexType"
    )
}

fn expr_enum_ctor(name: &str) -> Option<(&'static str, &'static str)> {
    const EXPR_DEFS: &[&str] = &[
        "EConst",
        "EArray",
        "EBinop",
        "EField",
        "EParenthesis",
        "EObjectDecl",
        "EArrayDecl",
        "ECall",
        "ENew",
        "EUnop",
        "EVars",
        "EFunction",
        "EBlock",
        "EFor",
        "EIf",
        "EWhile",
        "ESwitch",
        "ETry",
        "EReturn",
        "EUntyped",
        "EThrow",
        "ECast",
        "EDisplay",
        "ETernary",
        "ECheckType",
        "EMeta",
        "EIs",
    ];
    if let Some(v) = EXPR_DEFS.iter().find(|v| **v == name) {
        return Some(("ExprDef", v));
    }
    match name {
        "CInt" => Some(("Constant", "CInt")),
        "CFloat" => Some(("Constant", "CFloat")),
        "CString" => Some(("Constant", "CString")),
        "CIdent" => Some(("Constant", "CIdent")),
        "CRegexp" => Some(("Constant", "CRegexp")),
        "OpAssignOp" => Some(("Binop", "OpAssignOp")),
        "FNamed" => Some(("FunctionKind", "FNamed")),
        "TPType" => Some(("TypeParam", "TPType")),
        "TDClass" | "TDAbstract" | "TDAlias" | "TDField" => Some((
            "TypeDefKind",
            match name {
                "TDClass" => "TDClass",
                "TDAbstract" => "TDAbstract",
                "TDAlias" => "TDAlias",
                _ => "TDField",
            },
        )),
        "TPExpr" => Some(("TypeParam", "TPExpr")),
        // haxe.macro.Type — constructed when a macro rebuilds a type value it
        // took apart (`TType(td, [mono])`). Matching projects the same shape,
        // and Context.unify coerces it back to a TypeId.
        "TInst" => Some(("Type", "TInst")),
        "TEnum" => Some(("Type", "TEnum")),
        "TType" => Some(("Type", "TType")),
        "TAbstract" => Some(("Type", "TAbstract")),
        "TAnonymous" => Some(("Type", "TAnonymous")),
        "TFun" => Some(("Type", "TFun")),
        "TMono" => Some(("Type", "TMono")),
        "TDynamic" => Some(("Type", "TDynamic")),
        "TLazy" => Some(("Type", "TLazy")),
        _ => None,
    }
}

/// Recognise enum-constructor calls from `haxe.macro.Expr.FieldType` —
/// e.g. `FFun({args, ret, expr})` — and report the variant tag we want
/// to surface as the `kind` field of the resulting object. None means
/// the identifier isn't an enum constructor and should fall through to
/// the normal undefined-variable error.
fn enum_ctor_tag(name: &str) -> Option<&'static str> {
    match name {
        // haxe.macro.Expr.FieldType
        "FVar" => Some("FVar"),
        "FFun" => Some("FFun"),
        "FProp" => Some("FProp"),
        // haxe.macro.Expr.ComplexType
        "TPath" => Some("TPath"),
        "TFunction" => Some("TFunction"),
        "TAnonymous" => Some("TAnonymous"),
        "TParent" => Some("TParent"),
        "TExtend" => Some("TExtend"),
        "TOptional" => Some("TOptional"),
        _ => None,
    }
}

/// The haxe.macro enum and constructor of a value built in object form by
/// `build_enum_ctor_value`.
pub(super) fn object_enum_constructor(value: &MacroValue) -> Option<(&'static str, String)> {
    let MacroValue::Object(fields) = value.underlying() else {
        return None;
    };
    let tag = fields.read().get("kind")?.as_string()?.to_string();
    let owner = match enum_ctor_tag(&tag)? {
        "FVar" | "FFun" | "FProp" => "haxe.macro.FieldType",
        _ => "haxe.macro.ComplexType",
    };
    Some((owner, tag))
}

/// The constructor arguments of an object-form haxe.macro enum value.
fn object_enum_parameters(value: &MacroValue) -> Vec<MacroValue> {
    let MacroValue::Object(fields) = value.underlying() else {
        return Vec::new();
    };
    let fields = fields.read();
    if let Some(MacroValue::Array(args)) = fields.get("__args__").or_else(|| fields.get("args")) {
        return args.read().to_vec();
    }
    let payload = fields
        .iter()
        .filter(|(key, _)| key.as_str() != "kind")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    vec![MacroValue::object(payload)]
}

/// Construct the object form of an enum-constructor call.
///
/// For tagged variants like `FFun(payload)` where the single argument is
/// already an Object, we merge the payload's fields into the result and
/// store the variant tag under `kind` — that's the shape
/// `value_to_class_field` reads.
///
/// For other shapes (multiple args, non-object args), we fall back to
/// `{kind: tag, args: [...]}`.
fn build_enum_ctor_value(tag: &'static str, args: &[MacroValue]) -> MacroValue {
    let mut map = ObjectFields::new();
    map.insert("kind".to_string(), MacroValue::String(Arc::from(tag)));
    if matches!(tag, "FVar" | "FProp") {
        let keys: &[&str] = if tag == "FVar" {
            &["type", "expr"]
        } else {
            &["get", "set", "type", "expr"]
        };
        for (index, key) in keys.iter().enumerate() {
            map.insert(
                (*key).into(),
                args.get(index).cloned().unwrap_or(MacroValue::Null),
            );
        }
        map.insert("__args__".into(), MacroValue::array(args.to_vec()));
        return MacroValue::object(map);
    }
    if args.len() == 1 {
        if let MacroValue::Object(payload) = &args[0] {
            for (k, v) in payload.read().iter() {
                if k != "kind" {
                    map.insert(k.clone(), v.clone());
                }
            }
            return MacroValue::object(map);
        }
    }
    map.insert("args".to_string(), MacroValue::array(args.to_vec()));
    MacroValue::object(map)
}

/// Recognise the bare-identifier form of `haxe.macro.Expr.Access` enum
/// constructors so build-macro bodies that use `APublic`, `AInline`, etc.
/// can be interpreted without an actual enum table.
///
/// Returns the matching string token (`"Public"`, `"Inline"`, …) — the
/// representation `value_to_class_field` already understands.
fn enum_ident_as_string(name: &str) -> Option<&'static str> {
    match name {
        // haxe.macro.Expr.Access — used in @:build-generated `Field.access`.
        "APublic" => Some("Public"),
        "APrivate" => Some("Private"),
        "AStatic" => Some("Static"),
        "AOverride" => Some("Override"),
        "ADynamic" => Some("Dynamic"),
        "AInline" => Some("Inline"),
        "AMacro" => Some("Macro"),
        "AFinal" => Some("Final"),
        "AExtern" => Some("Extern"),
        _ => None,
    }
}

/// Collect all free variable references from an expression AST.
///
/// Walks the expression tree and collects all `Ident` names that appear,
/// excluding names that are bound by local `var` declarations or function parameters.
/// This is used for selective closure capture — only variables actually referenced
/// in the closure body need to be captured from the enclosing scope.
fn collect_free_vars(
    expr: &Expr,
    bound: &mut std::collections::BTreeSet<String>,
    free: &mut std::collections::BTreeSet<String>,
) {
    match &expr.kind {
        ExprKind::This => {
            free.insert("this".into());
        }

        ExprKind::Ident(name) => {
            if !bound.contains(name) {
                free.insert(name.clone());
            }
        }
        ExprKind::Var {
            name,
            type_hint,
            expr: init,
            ..
        }
        | ExprKind::Final {
            name,
            type_hint,
            expr: init,
            ..
        } => {
            if let Some(init) = init {
                collect_free_vars(init, bound, free);
            }
            collect_name_splice(name, bound, free);
            if let Some(ty) = type_hint {
                collect_type_splices(ty, bound, free);
            }
            bound.insert(name.clone());
        }
        ExprKind::Function(func) => {
            let mut inner_bound = bound.clone();
            for p in &func.params {
                inner_bound.insert(p.name.clone());
            }
            for p in &func.params {
                collect_name_splice(&p.name, bound, free);
                if let Some(ty) = &p.type_hint {
                    collect_type_splices(ty, bound, free);
                }
                if let Some(default) = &p.default_value {
                    collect_free_vars(default, &mut inner_bound, free);
                }
            }
            collect_name_splice(&func.name, bound, free);
            if let Some(ty) = &func.return_type {
                collect_type_splices(ty, bound, free);
            }
            if let Some(body) = &func.body {
                collect_free_vars(body, &mut inner_bound, free);
            }
        }
        ExprKind::Arrow { params, expr: body } => {
            let mut inner_bound = bound.clone();
            for p in params {
                inner_bound.insert(p.name.clone());
            }
            for p in params {
                collect_name_splice(&p.name, bound, free);
                if let Some(ty) = &p.type_hint {
                    collect_type_splices(ty, bound, free);
                }
            }
            collect_free_vars(body, &mut inner_bound, free);
        }
        ExprKind::Block(elements) => {
            let mut block_bound = bound.clone();
            for elem in elements {
                if let parser::BlockElement::Expr(e) = elem {
                    collect_free_vars(e, &mut block_bound, free);
                }
            }
        }
        ExprKind::For {
            var,
            key_var,
            iter,
            body,
            ..
        } => {
            collect_free_vars(iter, bound, free);
            collect_name_splice(var, bound, free);
            if let Some(key) = key_var {
                collect_name_splice(key, bound, free);
            }
            let mut for_bound = bound.clone();
            for_bound.insert(var.clone());
            collect_free_vars(body, &mut for_bound, free);
        }
        ExprKind::While { cond, body } | ExprKind::DoWhile { body, cond } => {
            collect_free_vars(cond, bound, free);
            collect_free_vars(body, bound, free);
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_free_vars(cond, bound, free);
            collect_free_vars(then_branch, bound, free);
            if let Some(e) = else_branch {
                collect_free_vars(e, bound, free);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_free_vars(left, bound, free);
            collect_free_vars(right, bound, free);
        }
        ExprKind::Unary { expr: inner, .. } => {
            collect_free_vars(inner, bound, free);
        }
        ExprKind::Call { expr: callee, args } => {
            collect_free_vars(callee, bound, free);
            for a in args {
                collect_free_vars(a, bound, free);
            }
        }
        ExprKind::Field {
            expr: obj, field, ..
        } => {
            collect_free_vars(obj, bound, free);
            if let Some(name) = field.strip_prefix('$')
                && !bound.contains(name)
            {
                free.insert(name.to_string());
            }
        }
        ExprKind::DollarIdent { name, arg } => match arg {
            Some(value) => collect_free_vars(value, bound, free),
            None if !bound.contains(name) => {
                free.insert(name.clone());
            }
            None => {}
        },
        ExprKind::ArrayComprehension { for_parts, expr } => {
            let mut inner_bound = bound.clone();
            for part in for_parts {
                collect_free_vars(&part.iter, &mut inner_bound, free);
                inner_bound.insert(part.var.clone());
                inner_bound.extend(part.key_var.iter().cloned());
            }
            collect_free_vars(expr, &mut inner_bound, free);
        }
        ExprKind::MapComprehension {
            for_parts,
            key,
            value,
        } => {
            let mut inner_bound = bound.clone();
            for part in for_parts {
                collect_free_vars(&part.iter, &mut inner_bound, free);
                inner_bound.insert(part.var.clone());
                inner_bound.extend(part.key_var.iter().cloned());
            }
            collect_free_vars(key, &mut inner_bound, free);
            collect_free_vars(value, &mut inner_bound, free);
        }
        ExprKind::Index { expr: obj, index } => {
            collect_free_vars(obj, bound, free);
            collect_free_vars(index, bound, free);
        }
        ExprKind::Array(items) => {
            for item in items {
                collect_free_vars(item, bound, free);
            }
        }
        ExprKind::Object(fields) => {
            for f in fields {
                collect_name_splice(&f.name, bound, free);
                collect_free_vars(&f.expr, bound, free);
            }
        }
        ExprKind::Assign { left, right, .. } => {
            collect_free_vars(left, bound, free);
            collect_free_vars(right, bound, free);
        }
        ExprKind::Return(Some(inner)) | ExprKind::Throw(inner) | ExprKind::Paren(inner) => {
            collect_free_vars(inner, bound, free);
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_free_vars(cond, bound, free);
            collect_free_vars(then_expr, bound, free);
            collect_free_vars(else_expr, bound, free);
        }
        ExprKind::Switch {
            expr: scrutinee,
            cases,
            default,
        } => {
            collect_free_vars(scrutinee, bound, free);
            for case in cases {
                for pattern in &case.patterns {
                    collect_pattern_free_vars(pattern, bound, free);
                }
                if let Some(guard) = &case.guard {
                    collect_free_vars(guard, bound, free);
                }
                collect_free_vars(&case.body, bound, free);
            }
            if let Some(d) = default {
                collect_free_vars(d, bound, free);
            }
        }
        ExprKind::Try {
            expr: body,
            catches,
            ..
        } => {
            collect_free_vars(body, bound, free);
            for c in catches {
                let mut catch_bound = bound.clone();
                catch_bound.insert(c.var.clone());
                collect_name_splice(&c.var, bound, free);
                if let Some(ty) = &c.type_hint {
                    collect_type_splices(ty, bound, free);
                }
                collect_free_vars(&c.body, &mut catch_bound, free);
            }
        }
        ExprKind::StringInterpolation(parts) => {
            for part in parts {
                if let parser::StringPart::Interpolation(e) = part {
                    collect_free_vars(e, bound, free);
                }
            }
        }
        ExprKind::Cast {
            expr: inner,
            type_hint,
        } => {
            if let Some(ty) = type_hint {
                collect_type_splices(ty, bound, free);
            }
            collect_free_vars(inner, bound, free);
        }
        ExprKind::TypeCheck {
            expr: inner,
            type_hint,
        } => {
            collect_type_splices(type_hint, bound, free);
            collect_free_vars(inner, bound, free);
        }
        ExprKind::Macro(inner)
        | ExprKind::Reify(inner)
        | ExprKind::Untyped(inner)
        | ExprKind::Inline(inner) => {
            collect_free_vars(inner, bound, free);
        }
        ExprKind::Meta { meta, expr } => {
            for value in &meta.params {
                collect_free_vars(value, bound, free);
            }
            collect_free_vars(expr, bound, free);
        }
        ExprKind::New { params, args, .. } => {
            for ty in params {
                collect_type_splices(ty, bound, free);
            }
            for a in args {
                collect_free_vars(a, bound, free);
            }
        }
        _ => {}
    }
}

/// A name written `$name` or `$i{name}` in a quote uses the variable `name`.
fn collect_name_splice(
    written: &str,
    bound: &std::collections::BTreeSet<String>,
    free: &mut std::collections::BTreeSet<String>,
) {
    let Some(var) = written.strip_prefix('$') else {
        return;
    };
    let var = var
        .strip_prefix("i{")
        .and_then(|var| var.strip_suffix('}'))
        .unwrap_or(var);
    if !bound.contains(var) {
        free.insert(var.to_string());
    }
}

/// A type written `$name` in a quote uses the variable `name`.
fn collect_type_splices(
    ty: &parser::Type,
    bound: &std::collections::BTreeSet<String>,
    free: &mut std::collections::BTreeSet<String>,
) {
    use parser::Type;
    match ty {
        Type::Path { path, params, .. } => {
            if path.package.is_empty() && path.sub.is_none() && params.is_empty() {
                collect_name_splice(&path.name, bound, free);
            }
            for param in params {
                collect_type_splices(param, bound, free);
            }
        }
        Type::Function { params, ret, .. } => {
            for param in params {
                collect_type_splices(param, bound, free);
            }
            collect_type_splices(ret, bound, free);
        }
        Type::Anonymous { fields, .. } => {
            for field in fields {
                collect_type_splices(&field.type_hint, bound, free);
            }
        }
        Type::Optional { inner, .. }
        | Type::Parenthesis { inner, .. }
        | Type::Named { inner, .. } => collect_type_splices(inner, bound, free),
        Type::Intersection { left, right, .. } => {
            collect_type_splices(left, bound, free);
            collect_type_splices(right, bound, free);
        }
        Type::Const { .. } | Type::Wildcard { .. } => {}
    }
}

/// The variables a case pattern uses: `case $pattern:` and an extractor's expression.
fn collect_pattern_free_vars(
    pattern: &parser::Pattern,
    bound: &mut std::collections::BTreeSet<String>,
    free: &mut std::collections::BTreeSet<String>,
) {
    use parser::Pattern as P;
    match pattern {
        P::Const(expr) => collect_free_vars(expr, bound, free),
        P::Constructor { params, .. } => {
            for param in params {
                collect_pattern_free_vars(param, bound, free);
            }
        }
        P::Array(items) | P::Or(items) => {
            for item in items {
                collect_pattern_free_vars(item, bound, free);
            }
        }
        P::ArrayRest { elements, .. } => {
            for item in elements {
                collect_pattern_free_vars(item, bound, free);
            }
        }
        P::Object { fields } => {
            for (_, field) in fields {
                collect_pattern_free_vars(field, bound, free);
            }
        }
        P::Extractor { expr, value } => {
            collect_free_vars(expr, bound, free);
            collect_pattern_free_vars(value, bound, free);
        }
        P::Bind { pattern, .. } => collect_pattern_free_vars(pattern, bound, free),
        P::Var(_) | P::Type { .. } | P::Null | P::Underscore => {}
    }
}

/// Get the set of free variables in a function body, excluding parameter names
fn get_free_vars_for_closure(
    body: &Expr,
    params: &[MacroParam],
) -> std::collections::BTreeSet<String> {
    let mut bound = std::collections::BTreeSet::new();
    for p in params {
        bound.insert(p.name.clone());
    }
    let mut free = std::collections::BTreeSet::new();
    collect_free_vars(body, &mut bound, &mut free);
    free
}

/// Extract a string from a MacroValue, unwrapping Expr wrappers.
fn value_to_string(val: &MacroValue) -> String {
    match val {
        MacroValue::String(s) => s.to_string(),
        MacroValue::Int(n) => n.to_string(),
        MacroValue::Float(f) => f.to_string(),
        MacroValue::Expr(_) => {
            let unwrapped = ast_bridge::unwrap_expr_value(val);
            if matches!(unwrapped, MacroValue::Expr(_)) {
                val.to_display_string()
            } else {
                value_to_string(&unwrapped)
            }
        }
        _ => val.to_display_string(),
    }
}

/// Extract a qualified class name and method from a nested Field chain.
///
/// For `haxe.macro.Context.parse(...)`, the callee is:
///   Field { expr: Field { expr: Field { Ident("haxe"), "macro" }, "Context" }, "parse" }
///
/// This function is called with `base = Field{..., "Context"}` and `method = "parse"`.
/// It walks the nested Field chain to build "haxe.macro.Context" and returns it
/// along with the method name.
fn extract_qualified_call<'a>(base: &'a Expr, method: &'a str) -> Option<(String, &'a str)> {
    // base should be a Field chain ending in the class name
    // Walk the chain to collect path segments
    let mut segments = Vec::new();
    let mut current = base;
    loop {
        match &current.kind {
            ExprKind::Field {
                expr: inner, field, ..
            } => {
                segments.push(field.as_str());
                current = inner;
            }
            ExprKind::Ident(name) => {
                segments.push(name.as_str());
                break;
            }
            _ => return None,
        }
    }
    // segments are in reverse order: ["Context", "macro", "haxe"]
    segments.reverse();
    let qualified = segments.join(".");
    Some((qualified, method))
}

/// Build an import map from a parsed file's import declarations.
///
/// Maps short class names to their fully qualified paths:
/// - `import haxe.macro.Context;` → "Context" → "haxe.macro.Context"
/// - `import haxe.macro.Context as Ctx;` → "Ctx" → "haxe.macro.Context"
/// - `import haxe.macro.*;` → not resolved here (wildcard)
/// Class names resolved against one import map.
struct ResolvedNames {
    /// Held so that no other map takes this one's address, or changes it in place.
    _imports: Arc<BTreeMap<String, String>>,
    /// By the class whose macro code runs, then by the name asked about.
    by_owner: rustc_hash::FxHashMap<String, OwnerNames>,
    /// The `using` classes declaring a static method of this name.
    extensions: rustc_hash::FxHashMap<String, Arc<Vec<String>>>,
}

/// What the scope of one macro class has resolved so far.
#[derive(Default)]
struct OwnerNames {
    classes: rustc_hash::FxHashMap<String, String>,
    /// The enum constructor a bare name stands for.
    constructors: rustc_hash::FxHashMap<String, Option<(String, usize)>>,
    /// Whether a type named without a path is neither an alias, a
    /// `@:structInit` class nor an abstract: values of it need no conversion.
    plain_types: rustc_hash::FxHashMap<String, bool>,
}

/// Key under which `build_import_map` records the classes brought in by a
/// wildcard import. `*` is not a legal Haxe identifier, so it cannot collide
/// with a real short name.
pub const WILDCARD_OWNERS_KEY: &str = "*";

pub(super) const USING_OWNERS_KEY: &str = "<using>";

/// The `Type` function a `haxe.EnumValueTools` method on an enum value forwards to.
fn enum_value_tool(method: &str) -> Option<&'static str> {
    match method {
        "getName" => Some("enumConstructor"),
        "getIndex" => Some("enumIndex"),
        "getParameters" => Some("enumParameters"),
        "equals" => Some("enumEq"),
        _ => None,
    }
}

pub(super) fn build_file_import_map(file: &parser::HaxeFile) -> BTreeMap<String, String> {
    let mut imports = build_import_map(&file.imports);
    imports.insert(
        USING_OWNERS_KEY.into(),
        file.using
            .iter()
            .map(|using| using.path.join("."))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    imports
}

pub fn build_import_map(imports: &[parser::Import]) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for import in imports {
        match &import.mode {
            parser::ImportMode::Normal => {
                // import haxe.macro.Context → short name is last segment
                if let Some(last) = import.path.last() {
                    let qualified = import.path.join(".");
                    map.insert(last.clone(), qualified);
                }
            }
            parser::ImportMode::Alias(alias) => {
                // import haxe.macro.Context as Ctx → alias maps to full path
                let qualified = import.path.join(".");
                map.insert(alias.clone(), qualified);
            }
            parser::ImportMode::Wildcard | parser::ImportMode::WildcardWithExclusions(_) => {
                // `import haxe.macro.Context.*` puts that class's statics in
                // scope UNQUALIFIED, which is how the corpus's own HelperMacros
                // calls typeof/typeExpr/currentPos. Untracked, every one of
                // those was an undefined variable and the macro never
                // registered -- the call then fell through to a method that
                // does not exist ("Cannot access field 'typeError'").
                //
                // The owners are collected under a key no Haxe identifier can
                // spell, so the map keeps its shape for every existing reader.
                let qualified = import.path.join(".");
                if let Some(last) = import.path.last() {
                    map.entry(last.clone()).or_insert_with(|| qualified.clone());
                }
                let slot = map.entry(WILDCARD_OWNERS_KEY.to_string()).or_default();
                if !slot.is_empty() {
                    slot.push('\n');
                }
                slot.push_str(&qualified);
            }
            parser::ImportMode::Field(field) => {
                map.insert(
                    field.clone(),
                    format!("{}.{}", import.path.join("."), field),
                );
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bytecode_tier_is_on_unless_switched_off() {
        assert!(MacroInterpreter::vm_enabled(None));
        for on in ["1", "on", ""] {
            assert!(MacroInterpreter::vm_enabled(Some(on)));
        }
        for off in ["0", "off", "false"] {
            assert!(!MacroInterpreter::vm_enabled(Some(off)));
        }
    }

    #[test]
    fn a_typer_type_matches_the_declared_macro_type() {
        let interp = MacroInterpreter::new(MacroRegistry::new());
        let declared = parser::Type::Path {
            path: parser::TypePath {
                package: vec!["haxe".into(), "macro".into()],
                name: "Type".into(),
                sub: None,
            },
            params: Vec::new(),
            span: Span::default(),
        };
        let found = MacroValue::Type(crate::tast::TypeId::from_raw(7));
        assert!(interp.value_matches_type(&found, &declared));
        assert!(!interp.value_matches_type(&MacroValue::Int(1), &declared));
    }

    fn eval(source: &str) -> Result<MacroValue, MacroError> {
        let full_source = format!("class Test {{ static function main() {{ {} }} }}", source);
        let file =
            parser::parse_haxe_file("test.hx", &full_source, false).expect("parse should succeed");

        let registry = MacroRegistry::new();
        let mut interp = MacroInterpreter::new(registry);

        // Find the main function body
        if let Some(decl) = file.declarations.first() {
            if let parser::TypeDeclaration::Class(class) = decl {
                for field in &class.fields {
                    if let parser::ClassFieldKind::Function(func) = &field.kind {
                        if func.name == "main" {
                            if let Some(body) = &func.body {
                                return match interp.eval_expr(body) {
                                    Ok(val) => Ok(val),
                                    // Unwrap return control flow into a normal result
                                    Err(MacroError::Return { value }) => {
                                        Ok(value.map(|v| *v).unwrap_or(MacroValue::Null))
                                    }
                                    Err(e) => Err(e),
                                };
                            }
                        }
                    }
                }
            }
        }
        Ok(MacroValue::Null)
    }

    #[test]
    fn local_receivers_shadow_static_classes() {
        let value = eval(
            r#"
            var Std = { string: function(value:Int):String return "local:" + value; };
            var text = "abc";
            return Std.string(text.charCodeAt(1));
        "#,
        )
        .unwrap();
        assert_eq!(value.as_string(), Some("local:98"));
        assert_eq!(
            eval("return \"abc\".fastCodeAt(1);").unwrap(),
            MacroValue::Int(98)
        );
        assert_eq!(
            eval("return \"abc\".fastCodeAt(4);").unwrap(),
            MacroValue::Int(-1)
        );
    }

    #[test]
    fn character_codes_and_escapes_follow_the_standard_library() {
        assert_eq!(
            eval("return 'b'.code + \"a\".code;").unwrap(),
            MacroValue::Int(195)
        );
        assert_eq!(
            eval("return switch (98) { case 'a'.code: 1; case 'b'.code: 2; default: 3; };")
                .unwrap(),
            MacroValue::Int(2)
        );
        assert_eq!(
            eval(r#"return StringTools.htmlEscape("a<b>&\"'");"#)
                .unwrap()
                .as_string(),
            Some("a&lt;b&gt;&amp;\"'")
        );
        assert_eq!(
            eval(r#"return StringTools.htmlEscape("é<\"'", true);"#)
                .unwrap()
                .as_string(),
            Some("é&lt;&quot;&#039;")
        );
        assert_eq!(
            eval(r#"return "abc".charAt(1) + "é".charAt(0) + "abc".charAt(9);"#)
                .unwrap()
                .as_string(),
            Some("bé")
        );
    }

    #[test]
    fn class_members_are_read_afresh_where_they_are_written() {
        let file = parser::parse_haxe_file(
            "members.hx",
            r#"
class Counter {
 public static var count = 0;
 public static function bump():Int { count = count + 1; return count; }
}
enum abstract Mode(Int) { var Fast = 1; var Slow = 2; }
class Probe {
 public static function shadow(Counter:{count:Int}):Int return Counter.count;
 public static function check():Bool {
  var seen = [], modes = [];
  for (i in 0...3) { Counter.bump(); seen.push(Counter.count); }
  for (i in 0...2) modes.push(switch (i + 1) { case Mode.Fast: "fast"; case Mode.Slow: "slow"; default: "?"; });
  return seen.join(",") == "1,2,3" && modes.join(",") == "fast,slow" && shadow({count: 7}) == 7;
 }
}
"#,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let mut interpreter = MacroInterpreter::with_class_registry(
            MacroRegistry::new(),
            Default::default(),
            Arc::new(classes),
        );
        assert_eq!(
            interpreter
                .try_static_call("Probe", "check", &[], SourceLocation::unknown())
                .unwrap(),
            Some(MacroValue::Bool(true))
        );
    }

    #[test]
    fn methods_run_with_their_own_instance_and_class_scope() {
        let file = parser::parse_haxe_file(
            "methods.hx",
            r#"
class Cursor {
 var i = 0;
 final text:String;
 public function new(text:String) { this.text = text; }
 function more():Bool return i < text.length;
 function step():Void { i++; }
 public function count(of:String):Int {
  var found = 0;
  while (more()) { if (text.charAt(i) == of) found++; step(); }
  return found;
 }
}
class Probe {
 public static function check():Bool {
  var a = new Cursor("banana"), b = new Cursor("bandana");
  return a.count("a") == 3 && b.count("a") == 3 && a.count("n") == 0 && b.count("d") == 0;
 }
}
"#,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let mut interpreter = MacroInterpreter::with_class_registry(
            MacroRegistry::new(),
            Default::default(),
            Arc::new(classes),
        );
        // The second count on each cursor starts where the first ended.
        assert_eq!(
            interpreter
                .try_static_call("Probe", "check", &[], SourceLocation::unknown())
                .unwrap(),
            Some(MacroValue::Bool(true))
        );
    }

    #[test]
    fn closures_retain_declaration_imports_across_callers() {
        let mut classes = ClassRegistry::new();
        for (path, source) in [
            (
                "a/Value.hx",
                "package a; class Value { public static function label():String return \"a\"; }",
            ),
            (
                "b/Value.hx",
                "package b; class Value { public static function label():String return \"b\"; }",
            ),
            (
                "First.hx",
                "import a.Value; class First { public static function callback():Void->String return function() return Value.label(); }",
            ),
            (
                "Second.hx",
                "import b.Value; class Second { public static function check():String { var callback = First.callback(); return Value.label() + callback() + Value.label(); } }",
            ),
        ] {
            let file = parser::parse_haxe_file(path, source, false).unwrap();
            classes.register_file(&file);
        }
        let mut interpreter = MacroInterpreter::with_class_registry(
            MacroRegistry::new(),
            Default::default(),
            Arc::new(classes),
        );
        let value = interpreter
            .try_static_call("Second", "check", &[], SourceLocation::unknown())
            .unwrap()
            .unwrap();
        assert_eq!(value.as_string(), Some("bab"));
    }

    #[test]
    fn static_callbacks_preserve_actual_arguments() {
        let file = parser::parse_haxe_file("callbacks.hx", r#"
class StringTools {
 public static function trim(s:String):String return s;
 public static function replace(s:String, sub:String, by:String):String return s;
 public static function zero():Int return 7;
 public static function optional(first:String, ?second:String):String return second == null ? first : second;
 public static function count(...values:Int):Int return values.length;
}
class Probe {
 public static function check():Bool {
  var trim = StringTools.trim, replace = StringTools.replace;
  var zero = StringTools.zero, optional = StringTools.optional, count = StringTools.count;
  var rejected = try { trim("x", "y"); false; } catch (_:Dynamic) true;
  return [" one ", " two "].map(trim).join(",") == "one,two"
   && replace("ax", "x", "b") == "ab" && zero() == 7
   && optional("one") == "one" && optional("one", "two") == "two"
   && count() == 0 && count(1, 2, 3) == 3 && rejected;
 }
}
"#, false).unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let mut interpreter = MacroInterpreter::with_class_registry(
            MacroRegistry::new(),
            Default::default(),
            Arc::new(classes),
        );
        assert_eq!(
            interpreter
                .try_static_call("Probe", "check", &[], SourceLocation::unknown())
                .unwrap(),
            Some(MacroValue::Bool(true))
        );
    }

    #[test]
    fn maps_preserve_aliases_through_nested_helpers_and_closures() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                let file = parser::rd::rd_parse(
                    include_str!("../../tests/haxe/macro_map_depth/MapDepth.hx"),
                    "MapDepth.hx",
                    false,
                    false,
                )
                .unwrap();
                let mut classes = ClassRegistry::new();
                classes.register_file(&file);
                let mut interp = MacroInterpreter::with_class_registry(
                    MacroRegistry::new(),
                    Default::default(),
                    Arc::new(classes),
                );
                for _ in 0..3 {
                    assert_eq!(
                        interp
                            .try_static_call("MapDepth", "check", &[], SourceLocation::unknown())
                            .unwrap(),
                        Some(MacroValue::Bool(true))
                    );
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// Runs `class P`'s static macro `name` on the interpreter and on the VM and
    /// returns both results, after checking the VM took the body.
    fn on_both_engines(
        source: &str,
        name: &str,
        args: Vec<MacroValue>,
    ) -> (Result<MacroValue, String>, Result<MacroValue, String>) {
        let file = parser::rd::rd_parse(source, "P.hx", false, false).unwrap();
        let run = |vm: bool| {
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let mut interp = MacroInterpreter::new(registry);
            interp.scheduler = vm.then_some(MorselScheduler { threshold: 0 });
            let qualified = format!("P.{name}");
            let def = interp.registry.get_macro(&qualified).unwrap().clone();
            let result = interp
                .call_macro_def(&def, args.clone(), SourceLocation::unknown())
                .map_err(|error| error.to_string());
            assert_eq!(
                interp.is_compiled(&qualified),
                vm,
                "{name}: the VM should{} have taken the body",
                if vm { "" } else { " not" }
            );
            result
        };
        (run(false), run(true))
    }

    /// Like `on_both_engines`, with the file's classes registered, so the
    /// macro can call helper functions and use abstracts.
    fn on_both_engines_with_classes(
        source: &str,
        name: &str,
        args: Vec<MacroValue>,
    ) -> (Result<MacroValue, String>, Result<MacroValue, String>) {
        let file = parser::rd::rd_parse(source, "P.hx", false, false).unwrap();
        let run = |vm: bool| {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = vm.then_some(MorselScheduler { threshold: 0 });
            let qualified = format!("P.{name}");
            let def = interp.registry.get_macro(&qualified).unwrap().clone();
            let result = interp
                .call_macro_def(&def, args.clone(), SourceLocation::unknown())
                .map_err(|error| error.to_string());
            assert_eq!(interp.is_compiled(&qualified), vm);
            result
        };
        (run(false), run(true))
    }

    #[test]
    fn expression_writes_reach_every_alias_on_both_engines() {
        let source = r#"class P {
            public static macro function through_locals():String {
                var a = macro 1;
                var b = a;
                var held = [a];
                var box = { inner: a };
                a.expr = (macro 2).expr;
                return Std.string(b.expr) + Std.string(held[0].expr) + Std.string(box.inner.expr);
            }
            public static macro function through_a_call():String {
                var a = macro 1;
                var b = a;
                rewrite(a);
                return Std.string(b.expr);
            }
            static function rewrite(e:Expr):Void {
                e.expr = (macro 7).expr;
            }
        }"#;
        for name in ["through_locals", "through_a_call"] {
            let (interpreted, compiled) = on_both_engines_with_classes(source, name, Vec::new());
            let (interpreted, compiled) = (interpreted.unwrap(), compiled.unwrap());
            assert_eq!(
                interpreted.to_display_string(),
                compiled.to_display_string(),
                "{name}: the engines disagree"
            );
        }
        let (interpreted, _) = on_both_engines_with_classes(source, "through_locals", Vec::new());
        assert_eq!(
            interpreted.unwrap().to_display_string(),
            "EConst(CInt(2,null))EConst(CInt(2,null))EConst(CInt(2,null))"
        );
        let (interpreted, _) = on_both_engines_with_classes(source, "through_a_call", Vec::new());
        assert_eq!(
            interpreted.unwrap().to_display_string(),
            "EConst(CInt(7,null))"
        );
    }

    #[test]
    fn bytecode_agrees_with_the_interpreter() {
        let source = r#"class P {
            public static macro function arithmetic(a:Int, b:Int):Float {
                var x = a * b + 7 - a % 5;
                x += 3; x -= 1; x *= 2;
                var y = x / 4;
                var z = -a + (b << 2) + (a & 6) + (b | 1) + (a ^ b) + (b >> 1);
                return y + z + 0.5;
            }
            public static macro function counters(n:Int):Int {
                var i = 0; var total = 0;
                while (i < n) { total += i; i++; if (i == 7) continue; if (total > 100) break; }
                var j = n;
                do { total -= j; --j; } while (j > 0);
                for (k in 0...n) { total += k * 2; if (k == 3) break; }
                return total + i++ + ++i;
            }
            public static macro function arrays(n:Int):Int {
                var a = [1, 2, 3];
                a.push(n); a.push(n * 2);
                var sum = 0;
                for (v in a) { sum += v; if (sum < 20 && a.length < 8) a.push(1); }
                return sum * 100 + a.length + a[1] + (a[99] == null ? 1000 : 0);
            }
            public static macro function strings(s:String):String {
                var out = "";
                var i = 0;
                while (i < s.length) { out += s.charAt(i) + s.charCodeAt(i) + "-"; i++; }
                return out + s.charAt(99) + (s.charCodeAt(99) == null) + (s == "abc") + (s != "abd") + (s < "b");
            }
            public static macro function logic(a:Int, b:Int):Bool {
                var x = a > 3 && b > 3;
                var y = a > 3 || b > 3;
                var z = !x && !y;
                var w = (a == 0 ? null : a) == null;
                return x || z || w || (a > b && a < b) || (y && !w);
            }
            public static macro function math(a:Int, b:Float):Float {
                return Math.min(a, b) + Math.max(a, b) + Math.min(b, 2) + Math.max(a, 1.5);
            }
            public static macro function early(n:Int):Int {
                for (i in 0...n) { if (i * i > 50) return i; }
                if (n > 100) { return -1; }
                var r = 0;
                { var inner = n + 1; r = inner; }
                r;
            }
            public static macro function shadow(n:Int):Int {
                var x = n;
                { var x = 100; x++; n += x; }
                return x + n;
            }
            public static macro function typed(n:Int):Float {
                var f:Float = n;
                var g:Int = 3;
                return f / 2 + g;
            }
            public static macro function objects(n:Int):Int {
                var o = {a: n, b: n * 2};
                var p = {x: o, y: [n, n + 1], z: "s" + n};
                return o.a + o.b + p.x.a + p.y[1];
            }
            public static macro function shape(n:Int):Dynamic {
                var s = "k";
                return {first: n, second: [n, s], third: {inner: n * n}};
            }
            public static macro function empties(n:Int):Dynamic {
                var e = {};
                var list = [{}, {a: {}}];
                return [e, list, {k: {}}, n];
            }
            public static macro function switches(n:Int):Dynamic {
                var out = [];
                for (i in 0...n) {
                    var tag = switch (i) {
                        case 0: "zero";
                        case 1 | 2: "small" + i;
                        case x if (x > 5): "big" + (x + n);
                        case y: "mid" + y + n;
                    };
                    out.push(tag);
                }
                return out;
            }
            public static macro function patterns(v:Dynamic, n:Int):String {
                var r = switch (v) {
                    case null: "null";
                    case [a, 9]: "nine" + a;
                    case [a, b]: "pair" + a + b + n;
                    case {x: px, y: 2}: "obj" + px + n;
                    case "s": "str" + n;
                    default: "other" + n;
                };
                return r;
            }
            public static macro function maps(n:Int):Int {
                var m = [n => 1, n + 1 => 2, n => 3];
                return m[n] + m[n + 1] + (m[99] == null ? 100 : 0);
            }
        }"#;
        let int = MacroValue::Int;
        let string = |text: &str| MacroValue::String(text.into());
        let cases = [
            ("arithmetic", vec![int(9), int(4)]),
            ("arithmetic", vec![int(-3), int(11)]),
            ("counters", vec![int(10)]),
            ("counters", vec![int(40)]),
            ("arrays", vec![int(5)]),
            ("strings", vec![string("héllo")]),
            ("strings", vec![string("")]),
            ("logic", vec![int(5), int(1)]),
            ("logic", vec![int(0), int(0)]),
            ("math", vec![int(3), MacroValue::Float(2.5)]),
            ("early", vec![int(20)]),
            ("early", vec![int(3)]),
            ("shadow", vec![int(4)]),
            ("typed", vec![int(7)]),
            ("objects", vec![int(5)]),
            ("shape", vec![int(6)]),
            ("empties", vec![int(3)]),
            ("maps", vec![int(2)]),
            ("switches", vec![int(9)]),
            ("patterns", vec![MacroValue::Null, int(1)]),
            (
                "patterns",
                vec![MacroValue::array(vec![int(1), int(9)]), int(2)],
            ),
            (
                "patterns",
                vec![MacroValue::array(vec![int(1), int(2)]), int(3)],
            ),
            (
                "patterns",
                vec![MacroValue::array(vec![int(1), int(2), int(3)]), int(4)],
            ),
            ("patterns", vec![string("s"), int(5)]),
            ("patterns", vec![string("t"), int(6)]),
            (
                "patterns",
                vec![
                    MacroValue::object(
                        [("x".to_string(), int(5)), ("y".to_string(), int(2))].into(),
                    ),
                    int(7),
                ],
            ),
        ];
        for (name, args) in cases {
            let (interpreted, bytecode) = on_both_engines(source, name, args.clone());
            assert_eq!(
                format!("{interpreted:?}"),
                format!("{bytecode:?}"),
                "{name}({args:?})"
            );
        }
    }

    #[test]
    fn bytecode_hands_syntax_it_cannot_compile_to_the_interpreter() {
        let source = r#"class P {
            public static macro function closures(n:Int):Dynamic {
                var base = n * 2;
                var add = function(x) return x + base;
                var out = [];
                for (i in 0...4) { out.push(add(i)); }
                var doubled = [1, 2, 3].map(function(v) return v * n);
                return [out, doubled];
            }
            public static macro function loopfns(n:Int):Int {
                var fns = [];
                for (i in 0...n) { var k = i * 3; fns.push(function() return k + i); }
                var total = 0;
                for (f in fns) { total += f(); }
                return total;
            }
            public static macro function interpolation(n:Int):String {
                var s = "x";
                return 'n=${n} s=$s sum=${n + 1}';
            }
            public static macro function tries(n:Int):String {
                var log = "";
                try { log += "a"; if (n > 2) throw "big" + n; log += "b"; }
                catch (e:Dynamic) { log += "[" + e + "]"; }
                return log + n;
            }
            public static macro function fieldset(n:Int):Dynamic {
                var o = {a: 1, b: [n]};
                o.a = n + 5;
                o.b.push(n);
                o.a += 1;
                var arr = [0, 0];
                arr[1] = n;
                return [o, arr];
            }
            public static macro function newobj(n:Int):Int {
                var sb = new StringBuf();
                sb.add("a" + n);
                sb.add(n);
                return sb.toString().length;
            }
        }"#;
        let int = MacroValue::Int;
        for (name, args) in [
            ("closures", vec![int(3)]),
            ("loopfns", vec![int(5)]),
            ("interpolation", vec![int(4)]),
            ("tries", vec![int(1)]),
            ("tries", vec![int(7)]),
            ("fieldset", vec![int(2)]),
            ("newobj", vec![int(12)]),
        ] {
            let (interpreted, bytecode) = on_both_engines(source, name, args.clone());
            assert_eq!(
                format!("{interpreted:?}"),
                format!("{bytecode:?}"),
                "{name}({args:?})"
            );
        }
    }

    #[test]
    fn bytecode_reifies_with_its_locals() {
        let source = r#"class P {
            public static macro function quoted(n:Int):Expr {
                var e = macro $v{n} + 1;
                var f = macro $e * 2;
                return macro { var a = $f; a - 1; };
            }
            public static macro function spliced(n:Int):Expr {
                var items = [];
                for (i in 0...n) items.push(macro $v{i});
                return macro [$a{items}];
            }
            public static macro function positioned(n:Int):Expr {
                var at = n + 1;
                var e = macro $v{n};
                return macro @:pos(at) Builder.make($e);
            }
            public static macro function typed(n:Int):Expr {
                var name = "number";
                var hint = macro : Int;
                return macro ($name:$hint) -> $i{name} + $v{n};
            }
            public static macro function syntax(n:Int):Expr {
                var out = [];
                for (i in 0...n) {
                    out.push(macro { for (x in [1, 2]) { if (x > 1) break; else continue; } this; });
                }
                return macro [$a{out}];
            }
        }"#;
        for (name, args) in [
            ("quoted", vec![MacroValue::Int(3)]),
            ("spliced", vec![MacroValue::Int(4)]),
            ("positioned", vec![MacroValue::Int(5)]),
            ("typed", vec![MacroValue::Int(6)]),
            ("syntax", vec![MacroValue::Int(2)]),
        ] {
            let (interpreted, bytecode) = on_both_engines(source, name, args.clone());
            assert_eq!(
                format!("{interpreted:?}"),
                format!("{bytecode:?}"),
                "{name}({args:?})"
            );
        }
    }

    #[test]
    fn bytecode_shares_what_a_closure_changes_in_place() {
        let source = r#"class P {
            public static macro function sharing(n:Int):Dynamic {
                var seen = [];
                var tally = {count: 0};
                var note = function(v) { seen.push(v); tally.count = tally.count + v; };
                for (i in 0...n) note(i);
                seen[0] = 100;
                return [seen, tally.count];
            }
        }"#;
        let (interpreted, bytecode) = on_both_engines(source, "sharing", vec![MacroValue::Int(4)]);
        assert_eq!(format!("{interpreted:?}"), format!("{bytecode:?}"));
        assert!(format!("{bytecode:?}").contains("100"), "{bytecode:?}");
    }

    #[test]
    fn bytecode_calls_methods_on_fields_and_elements() {
        let source = r#"class P {
            public static macro function nested(n:Int):Dynamic {
                var box = {items: [], names: new Map(), grid: [[1], [2, 3]]};
                for (i in 0...n) {
                    box.items.push(i * 2);
                    box.grid[1].push(i);
                    box.names.set("k" + i, i);
                }
                var has = box.names.exists("k1");
                var got = box.names.get("k2");
                box.grid[0].push(box.items.length);
                return [box.items, box.grid, has, got, box.items.indexOf(4), box.grid[1].slice(1, 3)];
            }
        }"#;
        let (interpreted, bytecode) = on_both_engines(source, "nested", vec![MacroValue::Int(4)]);
        assert_eq!(format!("{interpreted:?}"), format!("{bytecode:?}"));
        assert!(bytecode.is_ok(), "{bytecode:?}");
    }

    #[test]
    fn bytecode_writes_a_changed_abstract_receiver_back_to_its_place() {
        let source = r#"
        abstract Count(Int) {
            public function new(v:Int) this = v;
            public function bump():Int { this = this + 1; return this; }
        }
        class P {
            public static macro function run(n:Int):Dynamic {
                var holder = {count: new Count(n), rows: [new Count(1), new Count(2)]};
                var a = holder.count.bump();
                var b = holder.rows[1].bump();
                return [a, b, holder.count, holder.rows[0], holder.rows[1]];
            }
        }"#;
        let (interpreted, bytecode) =
            on_both_engines_with_classes(source, "run", vec![MacroValue::Int(5)]);
        assert_eq!(format!("{interpreted:?}"), format!("{bytecode:?}"));
        assert!(bytecode.is_ok(), "{bytecode:?}");
    }

    #[test]
    fn bytecode_maps_agree_with_the_interpreter_at_scale() {
        let source = r#"class P {
            public static macro function big(n:Int):Dynamic {
                var m = new Map();
                for (i in 0...n) m.set("k" + i, i);
                var hits = 0;
                for (i in 0...n) if (m.exists("k" + (i * 2))) hits++;
                m.remove("k3");
                m.set("k5", 500);
                var numbers = new Map();
                numbers.set(1, "a");
                numbers.set(2.0, "b");
                numbers.set(2, "c");
                var keys = [];
                for (key in m.keys()) if (keys.length < 4) keys.push(key);
                return [hits, m.get("k5"), m.exists("k3"), m.get("k4"), numbers.get(2), numbers.get(1.0), keys];
            }
        }"#;
        let (interpreted, bytecode) = on_both_engines(source, "big", vec![MacroValue::Int(300)]);
        assert_eq!(format!("{interpreted:?}"), format!("{bytecode:?}"));
        assert!(bytecode.is_ok(), "{bytecode:?}");
    }

    #[test]
    fn bytecode_calls_sibling_helpers_repeatedly() {
        let source = r#"class P {
            static function add(a:Int, b:Int = 10):Int { return a + b; }
            static function twice(f:Int):Int { return add(f) + add(f, 1); }
            static function fact(n:Int):Int { return n <= 1 ? 1 : n * fact(n - 1); }
            static function walk(items:Array<Int>):Int {
                var total = 0;
                for (item in items) total += twice(item);
                return total;
            }
            public static macro function run(n:Int):Dynamic {
                var out = [];
                var i = 0;
                while (i < n) { out.push(add(i)); out.push(twice(i)); i++; }
                return [out, fact(8), walk([1, 2, 3]), add(1, 2)];
            }
        }"#;
        let (interpreted, bytecode) =
            on_both_engines_with_classes(source, "run", vec![MacroValue::Int(6)]);
        assert_eq!(format!("{interpreted:?}"), format!("{bytecode:?}"));
        assert!(bytecode.is_ok(), "{bytecode:?}");
    }

    #[test]
    fn bytecode_binds_typed_arguments_like_the_interpreter() {
        let source = r#"class P {
            static function mix(a:Float, b:String, c:Bool, d:Array<Int>, e:Dynamic, f:Int = 5):Dynamic {
                return [a, b, c, d.length, e, f];
            }
            static function half(a:Int):Float { return a / 2; }
            static function whole(a:Float):Int { return a; }
            static function pick(a:Int, b:Int = 3):Int { return a * b; }
            static function inner(a:Int):Int { return pick(a) + pick(a, null); }
            static function outer(a:Int):Int { return inner(a) + inner(a + 1); }
            public static macro function run():Dynamic {
                return [
                    mix(1, "x", true, [1, 2], null),
                    mix(2.5, "y", false, [], 7, 9),
                    mix(3, "z", true, [3], "d", null),
                    half(5), whole(4), pick(2), pick(2, null), outer(3),
                ];
            }
            public static macro function lossy():Dynamic { return whole(2.5); }
            public static macro function mismatch():Dynamic { return mix("a", 1, 2, 3, 4); }
        }"#;
        for name in ["run", "lossy", "mismatch"] {
            let (interpreted, bytecode) = on_both_engines_with_classes(source, name, vec![]);
            assert_eq!(
                format!("{interpreted:?}"),
                format!("{bytecode:?}"),
                "{name}"
            );
            if name == "run" {
                assert!(bytecode.is_ok(), "{bytecode:?}");
            }
        }
    }

    #[test]
    fn bytecode_shares_an_assigned_local_with_its_closure() {
        let source = r#"class P {
            public static macro function counter(n:Int):Int {
                var count = 0;
                var inc = function() { count++; };
                inc(); inc();
                return count + n;
            }
        }"#;
        let file = parser::rd::rd_parse(source, "P.hx", false, false).unwrap();
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, &file.filename).unwrap();
        let mut interp = MacroInterpreter::new(registry);
        interp.scheduler = Some(MorselScheduler { threshold: 0 });
        let def = interp.registry.get_macro("P.counter").unwrap().clone();
        let result = interp
            .call_macro_def(&def, vec![MacroValue::Int(10)], SourceLocation::unknown())
            .unwrap();
        assert_eq!(result, MacroValue::Int(12));
        assert!(interp.is_compiled("P.counter"));
    }

    #[test]
    fn bytecode_reports_the_interpreters_errors() {
        let source = r#"class P {
            public static macro function remainder(a:Int):Int { return a % 0; }
            public static macro function negate(a:String):Int { return -a; }
            public static macro function unbound():Int { return nothing + 1; }
        }"#;
        for (name, args) in [
            ("remainder", vec![MacroValue::Int(3)]),
            ("negate", vec![MacroValue::String("x".into())]),
            ("unbound", vec![]),
        ] {
            let (interpreted, bytecode) = on_both_engines(source, name, args);
            assert!(interpreted.is_err() && bytecode.is_err(), "{name}");
            let kind = |error: &str| error.split(':').next().unwrap_or_default().to_string();
            assert_eq!(
                kind(&interpreted.unwrap_err()),
                kind(&bytecode.unwrap_err()),
                "{name}"
            );
        }
    }

    /// Times a string-distance macro on each engine; run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn edit_distance_by_engine() {
        let file = parser::rd::rd_parse(
            r#"class T {
            public static macro function distance(a:String, b:String):Int {
                var previous = [];
                var j = 0;
                while (j < b.length + 1) { previous.push(j); j++; }
                var i = 1;
                while (i < a.length + 1) {
                    var row = [i];
                    var k = 1;
                    while (k < b.length + 1) {
                        row.push(Math.min(Math.min(row[k - 1] + 1, previous[k] + 1), previous[k - 1] + (a.charAt(i - 1) == b.charAt(k - 1) ? 0 : 1)));
                        k++;
                    }
                    previous = row;
                    i++;
                }
                return previous[b.length];
            }
        }"#,
            "T.hx",
            false,
            false,
        )
        .unwrap();
        let run = |vm: bool| {
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let mut interp = MacroInterpreter::new(registry);
            interp.scheduler = vm.then_some(MorselScheduler { threshold: 0 });
            let def = interp.registry.get_macro("T.distance").unwrap().clone();
            let args = || {
                vec![
                    MacroValue::String("ui-switch-icon-off".into()),
                    MacroValue::String("surface-elevated-hover".into()),
                ]
            };
            let first = interp
                .call_macro_def(&def, args(), SourceLocation::unknown())
                .unwrap();
            let start = std::time::Instant::now();
            let mut last = first.clone();
            for _ in 0..500 {
                last = interp
                    .call_macro_def(&def, args(), SourceLocation::unknown())
                    .unwrap();
            }
            assert_eq!(first, last);
            (start.elapsed(), last, interp.is_compiled("T.distance"))
        };
        // `BENCH_ENGINE=bytecode` or `=interpreter` runs one engine, for profiling.
        let only = std::env::var("BENCH_ENGINE").ok();
        if let Some(only) = only.as_deref() {
            let (time, _, compiled) = run(only == "bytecode");
            assert_eq!(compiled, only == "bytecode");
            eprintln!("bench: {only} {time:?} for 500 calls");
            MacroVm::profile_report();
            return;
        }
        let (walker, expected, _) = run(false);
        let (vm, actual, compiled) = run(true);
        assert_eq!(expected, actual);
        assert!(compiled, "the VM did not take the body");
        eprintln!("bench: interpreter {walker:?}, bytecode {vm:?} for 500 calls");
    }

    /// Times a tree build, breadth-first walk, interning and recursive
    /// evaluation on each engine; run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn traversal_by_engine() {
        let file = parser::rd::rd_parse(
            r#"class W {
            static function sum(node:Dynamic):Int {
                var total = node.id;
                for (kid in node.kids) total += sum(kid);
                return total;
            }
            static function evaluate(e:Dynamic):Int {
                return switch (e.op) {
                    case 0: e.value;
                    case 1: evaluate(e.left) + evaluate(e.right);
                    case _: evaluate(e.left) * evaluate(e.right) % 1000003;
                };
            }
            static function build(depth:Int, seed:Int):Dynamic {
                if (depth == 0) return {op: 0, value: seed % 10, left: null, right: null};
                return {op: depth % 2 + 1, value: 0, left: build(depth - 1, seed * 3 + 1), right: build(depth - 1, seed + depth)};
            }
            public static macro function work(n:Int):Int {
                var root = {id: 0, kids: [], name: "n0"};
                var nodes = [root];
                var next = 1;
                var i = 0;
                while (next < n) {
                    var parent = nodes[i];
                    var c = 0;
                    while (c < 3 && next < n) {
                        var kid = {id: next, kids: [], name: "n" + (next % 97)};
                        parent.kids.push(kid);
                        nodes.push(kid);
                        next++;
                        c++;
                    }
                    i++;
                }
                var out = [];
                var names = new Map();
                var interned = 0;
                var queue = [root];
                var head = 0;
                while (head < queue.length) {
                    var node = queue[head];
                    head++;
                    var k = 0;
                    while (k < 7) { out.push(node.id % 1000 + k); k++; }
                    if (!names.exists(node.name)) { names.set(node.name, interned); interned++; }
                    for (kid in node.kids) queue.push(kid);
                }
                var checksum = sum(root) % 1000003 + out.length + interned + names.get("n5");
                checksum += evaluate(build(12, 7));
                return checksum;
            }
        }"#,
            "W.hx",
            false,
            false,
        )
        .unwrap();
        let size = std::env::var("BENCH_N")
            .ok()
            .and_then(|size| size.parse().ok())
            .unwrap_or(20_000);
        let run = |vm: bool| {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = vm.then_some(MorselScheduler { threshold: 0 });
            let def = interp.registry.get_macro("W.work").unwrap().clone();
            let call = |interp: &mut MacroInterpreter| {
                interp
                    .call_macro_def(&def, vec![MacroValue::Int(size)], SourceLocation::unknown())
                    .unwrap()
            };
            let first = call(&mut interp);
            let mut times = Vec::new();
            for _ in 0..3 {
                let start = std::time::Instant::now();
                assert_eq!(first, call(&mut interp));
                times.push(start.elapsed());
            }
            (times, first, interp.is_compiled("W.work"))
        };
        let only = std::env::var("BENCH_ENGINE").ok();
        if let Some(only) = only.as_deref() {
            let (times, _, compiled) = run(only == "bytecode");
            assert_eq!(compiled, only == "bytecode");
            eprintln!("bench: {only} {times:?}");
            MacroVm::profile_report();
            return;
        }
        let (walker, expected, _) = run(false);
        let (vm, actual, compiled) = run(true);
        assert_eq!(expected, actual);
        assert!(compiled, "the VM did not take the body");
        eprintln!("bench: interpreter {walker:?}, bytecode {vm:?}");
    }

    /// Times calls from a loop to a small helper on each engine; run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn helper_calls_by_engine() {
        // BENCH_NESTED=1 calls the helper through a second helper.
        let helper = if std::env::var_os("BENCH_NESTED").is_some() {
            "nested"
        } else {
            "add"
        };
        let source = format!(
            r#"class H {{
            static function add(a:Int, b:Int):Int {{ return a + b; }}
            static function nested(a:Int, b:Int):Int {{ return add(a, b); }}
            public static macro function run(n:Int):Int {{
                var total = 0;
                var i = 0;
                while (i < n) {{ total = {helper}(total, i); i++; }}
                return total;
            }}
        }}"#
        );
        let file = parser::rd::rd_parse(&source, "H.hx", false, false).unwrap();
        let calls = 200_000;
        let run = |vm: bool| {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = vm.then_some(MorselScheduler { threshold: 0 });
            let def = interp.registry.get_macro("H.run").unwrap().clone();
            let call = |interp: &mut MacroInterpreter| {
                interp
                    .call_macro_def(
                        &def,
                        vec![MacroValue::Int(calls)],
                        SourceLocation::unknown(),
                    )
                    .unwrap()
            };
            let first = call(&mut interp);
            let mut times = Vec::new();
            for _ in 0..3 {
                let start = std::time::Instant::now();
                assert_eq!(first, call(&mut interp));
                times.push(start.elapsed() / calls as u32);
            }
            (times, first)
        };
        let only = std::env::var("BENCH_ENGINE").ok();
        if let Some(only) = only.as_deref() {
            eprintln!("bench: {only} per call {:?}", run(only == "bytecode").0);
            MacroVm::profile_report();
            return;
        }
        let (walker, expected) = run(false);
        let (vm, actual) = run(true);
        assert_eq!(expected, actual);
        eprintln!("bench: interpreter per call {walker:?}, bytecode per call {vm:?}");
    }

    /// Times object creation, field reads and an object-free loop on each
    /// engine; run with `--ignored --nocapture`. `BENCH_ONLY` picks one macro.
    #[test]
    #[ignore]
    fn object_ops_by_engine() {
        let file = parser::rd::rd_parse(
            r#"class P {
            public var x:Int;
            public var y:Int;
            public function new(x:Int, y:Int) { this.x = x; this.y = y; }
        }
        class Q {
            final d:String;
            var i = 0;
            var n = 0;
            public function new(d:String) { this.d = d; }
            static inline function digit(c:Int):Bool return c >= "0".code && c <= "9".code;
            public function scan():Int {
                i = 0;
                n = 0;
                while (i < d.length) {
                    if (digit(d.charCodeAt(i))) n++;
                    i++;
                }
                return n;
            }
            public function bump():Void { n += 1; }
            public function count():Int return n;
        }
        class O {
            public static macro function plain(n:Int):Int {
                var a = 1;
                var b = 2;
                var c = 3;
                var d = 4;
                var total = 0;
                var i = 0;
                while (i < n) { total += a + b + c + d; i++; }
                return total;
            }
            public static macro function reads(n:Int):Int {
                var o = {a: 1, b: 2, c: 3, d: 4};
                var total = 0;
                var i = 0;
                while (i < n) { total += o.a + o.b + o.c + o.d; i++; }
                return total;
            }
            public static macro function assigns(n:Int):Int {
                var last = 0;
                var i = 0;
                while (i < n) { last = i; i++; }
                return last;
            }
            public static macro function creates(n:Int):Int {
                var last = null;
                var i = 0;
                while (i < n) { last = {a: i, b: 2, c: 3, d: 4}; i++; }
                return last.a;
            }
            public static macro function wide_reads(n:Int):Int {
                var o = {f0: 1, f1: 2, f2: 3, f3: 4, f4: 5, f5: 6, f6: 7, f7: 8, f8: 9, f9: 10, f10: 11, f11: 12};
                var total = 0;
                var i = 0;
                while (i < n) { total += o.f11 + o.f8 + o.f5 + o.f2; i++; }
                return total;
            }
            public static macro function field_writes(n:Int):Int {
                var o = {a: 0, b: 0};
                var i = 0;
                while (i < n) { o.a = i; o.b += 1; i++; }
                return o.a + o.b;
            }
            public static macro function switches(n:Int):Int {
                var total = 0;
                var i = 0;
                while (i < n) {
                    total += switch (i % 4) { case 0: 1; case 1: 2; case 2 | 3: 3; default: 0; };
                    i++;
                }
                return total;
            }
            public static macro function instance_scans(n:Int):Int {
                var q = new Q("a1b22c");
                var total = 0;
                var k = 0;
                while (k < n) { total += q.scan(); k++; }
                return total;
            }
            public static macro function instance_calls(n:Int):Int {
                var q = new Q("");
                var k = 0;
                while (k < n) { q.bump(); k++; }
                return q.count();
            }
            public static macro function instance_reads(n:Int):Int {
                var p = new P(1, 2);
                var total = 0;
                var i = 0;
                while (i < n) { total += p.x + p.y + p.x + p.y; i++; }
                return total;
            }
        }"#,
            "O.hx",
            false,
            false,
        )
        .unwrap();
        let iterations = std::env::var("BENCH_N")
            .ok()
            .and_then(|count| count.parse().ok())
            .unwrap_or(200_000);
        let run = |name: &str, vm: bool| -> Result<Vec<std::time::Duration>, String> {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = vm.then_some(MorselScheduler { threshold: 0 });
            let def = interp
                .registry
                .get_macro(&format!("O.{name}"))
                .unwrap()
                .clone();
            let call = |interp: &mut MacroInterpreter| {
                interp
                    .call_macro_def(
                        &def,
                        vec![MacroValue::Int(iterations)],
                        SourceLocation::unknown(),
                    )
                    .map_err(|error| format!("{error:?}"))
            };
            let first = call(&mut interp)?;
            let mut times = Vec::new();
            for _ in 0..3 {
                let start = std::time::Instant::now();
                assert_eq!(first, call(&mut interp)?);
                times.push(start.elapsed() / iterations as u32);
            }
            Ok(times)
        };
        let only = std::env::var("BENCH_ENGINE").ok();
        let pick = std::env::var("BENCH_ONLY").ok();
        for name in [
            "plain",
            "reads",
            "assigns",
            "creates",
            "instance_reads",
            "instance_scans",
            "instance_calls",
            "wide_reads",
            "field_writes",
            "switches",
        ] {
            if pick.as_deref().is_some_and(|pick| pick != name) {
                continue;
            }
            let engines: &[bool] = match only.as_deref() {
                Some("bytecode") => &[true],
                Some(_) => &[false],
                None => &[false, true],
            };
            for &vm in engines {
                let engine = if vm { "bytecode" } else { "interpreter" };
                eprintln!("bench: {name} {engine} per iteration {:?}", run(name, vm));
            }
        }
        if only.is_some() {
            MacroVm::profile_report();
        }
    }

    #[test]
    fn promoted_maps_update_callers_and_closures_fall_back() {
        let file = parser::rd::rd_parse(
            r#"class Hot {
            public static macro function mutate(map:Map<String, Int>):Int {
                map.set("answer", 42);
                return map.get("answer");
            }
            public static macro function closure():Int {
                var get = function() return 42;
                return get();
            }
        }"#,
            "Hot.hx",
            false,
            false,
        )
        .unwrap();
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, &file.filename).unwrap();
        let mut interp = MacroInterpreter::new(registry);
        interp.scheduler = Some(MorselScheduler { threshold: 0 });
        for _ in 0..3 {
            let map = MacroValue::map(Vec::new());
            interp.env.define("caller", map.clone());
            let def = interp.registry.get_macro("Hot.mutate").unwrap().clone();
            assert_eq!(
                interp
                    .call_macro_def(&def, vec![map], SourceLocation::unknown())
                    .unwrap(),
                MacroValue::Int(42)
            );
            assert_eq!(
                interp
                    .env
                    .get("caller")
                    .unwrap()
                    .map_method("get", &[MacroValue::from_string("answer".into())]),
                Some(MacroValue::Int(42))
            );
            assert!(interp.is_compiled("Hot.mutate"));
            let def = interp.registry.get_macro("Hot.closure").unwrap().clone();
            assert_eq!(
                interp
                    .call_macro_def(&def, vec![], SourceLocation::unknown())
                    .unwrap(),
                MacroValue::Int(42)
            );
        }
    }

    #[test]
    fn sibling_helpers_take_precedence_over_unrelated_macro_names() {
        let file = parser::rd::rd_parse(
            r#"
            class AForeign {
                public static macro function make():haxe.macro.Expr { throw "foreign make"; }
                public static macro function finish():haxe.macro.Expr { throw "foreign finish"; }
            }
            class Builder {
                public static function run() { return make(); }
                static function make() { return finish(); }
                static function finish():Int { return 42; }
            }
        "#,
            "Builder.hx",
            false,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let mut macros = MacroRegistry::new();
        macros.scan_and_register(&file, &file.filename).unwrap();
        let mut interp =
            MacroInterpreter::with_class_registry(macros, Default::default(), Arc::new(classes));
        assert_eq!(
            interp
                .try_static_call("Builder", "run", &[], SourceLocation::unknown())
                .unwrap(),
            Some(MacroValue::Int(42))
        );
    }

    #[test]
    fn runtime_class_values_can_be_passed_to_type_checks() {
        assert_eq!(
            eval(
                r#"
            var stringType = String;
            var std = Std;
            if (stringType != String || stringType == "String") return false;
            if (std.string(stringType) != "Class<String>") return false;
            if (!Std.isOfType("icons", stringType)) return false;
            if (Std.isOfType([], stringType) || Std.isOfType("icons", "String")) return false;
            if (!Std.isOfType([], Array) || !Std.isOfType(true, Bool)) return false;
            if (!Std.isOfType(1, Float) || !Std.isOfType(1.0, Int)) return false;
            if (Std.isOfType(1.5, Int) || Std.isOfType(2147483648.0, Int)) return false;
            if (Std.isOfType(null, String) || Std.isOfType(null, Dynamic)) return false;
            return Std.isOfType(stringType, Dynamic);
        "#
            )
            .unwrap(),
            MacroValue::Bool(true)
        );
    }

    #[test]
    fn runtime_class_checks_follow_class_and_interface_parents() {
        let file = parser::rd::rd_parse(
            r#"
            package sample;
            interface Root {}
            interface Label extends Root {}
            class Base { public function new() {} }
            class Child extends Base implements Label {}
            class Unrelated {}
            class Probe {
                public static var marker = 3;
                public static function check() {
                    var kind = sample.Base;
                    var owner = sample.Probe;
                    var child = new sample.Child();
                    return owner.marker == 3 && kind == sample.Types.Base
                        && Std.isOfType(child, kind)
                        && Std.isOfType(child, sample.Child)
                        && Std.isOfType(child, sample.Label)
                        && Std.isOfType(child, sample.Root)
                        && !Std.isOfType(new sample.Base(), sample.Child)
                        && !Std.isOfType(child, sample.Unrelated);
                }
            }
        "#,
            "sample/Types.hx",
            false,
            false,
        )
        .unwrap();
        let mut classes = super::super::class_registry::ClassRegistry::new();
        classes.register_file(&file);
        let mut interp = MacroInterpreter::with_class_registry(
            MacroRegistry::new(),
            Default::default(),
            Arc::new(classes),
        );
        assert_eq!(
            interp
                .try_static_call("sample.Probe", "check", &[], SourceLocation::unknown())
                .unwrap(),
            Some(MacroValue::Bool(true))
        );
    }

    #[test]
    fn string_buffers_use_the_macro_host_with_native_portable_or_extern_declarations() {
        for declaration in [
            include_str!("../../haxe-std/StringBuf.hx"),
            r#"class StringBuf {
                var b:String;
                public var length(get, never):Int;
                public function new() { throw "target constructor executed"; }
                function get_length():Int { throw "target getter executed"; }
                public function add<T>(x:T):Void { throw "target method executed"; }
            }"#,
            r#"@:coreApi extern class StringBuf {
                var length(get, never):Int;
                function new():Void;
                private function get_length():Int;
                function add<T>(x:T):Void;
                function addChar(c:Int):Void;
                function addSub(s:String, pos:Int, ?len:Int):Void;
                function toString():String;
            }"#,
        ] {
            let file = parser::rd::rd_parse(declaration, "StringBuf.hx", false, false).unwrap();
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let probe = parser::rd::rd_parse(
                r#"class Probe { public static macro function check() {
                var buffer = new StringBuf();
                if (buffer.length != 0 || buffer.toString() != "") throw "empty buffer";
                var holder = {buffer: buffer};
                var append = function(b) { b.addChar(0x1F642); };
                append(holder.buffer);
                buffer.add("é");
                holder.buffer.addSub("a中cd", 1, 2);
                buffer.add(null);
                holder.buffer.addSub("xyz", 1, null);
                holder.buffer.addSub("ab", 1);
                if (buffer.toString() != "🙂é中cnullyzb" || buffer.length != 11)
                    throw "buffer alias or unicode";
                var other = new StringBuf();
                other.add(buffer.toString());
                if (Std.string(buffer) != buffer.toString() || Std.string(other) != buffer.toString()
                    || other.get_length() != 11)
                    throw "buffer rendering";
                other.add(42);
                if (buffer.length != 11 || other.length != 13) throw "independent buffer";
                return true;
            }}"#,
                "Probe.hx",
                false,
                false,
            )
            .unwrap();
            classes.register_file(&probe);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&probe, &probe.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = Some(MorselScheduler { threshold: 0 });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::Bool(true),
                );
            }
        }
    }

    #[test]
    fn field_reads_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Meter {
                public var base:Int;
                public var doubled(get, never):Int;
                public function new(base:Int) { this.base = base; }
                function get_doubled():Int { return base * 2; }
                public function describe():String { return "meter " + base; }
            }
            class Probe { public static macro function check() {
                var meter = new Meter(21);
                if (meter.base != 21 || meter.doubled != 42) throw "instance reads";
                meter.base = 5;
                if (meter.doubled != 10) throw "getter follows the field";
                var anonymous = {name: "n", kids: [1, 2], nothing: null};
                if (anonymous.name != "n" || anonymous.kids.length != 2) throw "anonymous reads";
                if (anonymous.nothing != null) throw "null field";
                var holder = {meter: meter};
                if (holder.meter.doubled != 10) throw "nested getter";
                var read = meter.describe;
                if (read() != "meter 5") throw "bound method";
                return true;
            }}"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::Bool(true),
                    "threshold {threshold:?}"
                );
            }
        }
    }

    #[test]
    fn one_read_site_follows_objects_of_every_shape_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Plain {
                public var x:Int;
                public var y:Int;
                public function new(x:Int, y:Int) { this.x = x; this.y = y; }
            }
            class Lazy {
                public var x:Int;
                public var twice(get, never):Int;
                public function new(x:Int) { this.x = x; }
                function get_twice():Int { return x * 2; }
            }
            class Probe {
                static function readX(o:Dynamic):Dynamic { return o.x; }
                static function readTwice(o:Dynamic):Dynamic { return o.twice; }
                public static macro function check() {
                    var seen = [];
                    var things:Array<Dynamic> = [{x: 1}, {y: 0, x: 2}, {x: 3, y: 0},
                        new Plain(4, 0), new Lazy(5), {a: 1, b: 2, c: 3, x: 6}];
                    for (round in 0...3) for (thing in things) seen.push(readX(thing));
                    var moved = {p: 1, x: 2, q: 3};
                    seen.push(readX(moved));
                    Reflect.deleteField(moved, "p");
                    seen.push(readX(moved));
                    Reflect.setField(moved, "p", 9);
                    Reflect.setField(moved, "x", 7);
                    seen.push(readX(moved));
                    seen.push(readTwice(new Lazy(8)));
                    seen.push(readTwice(new Lazy(9)));
                    return seen.join(",");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::String(Arc::from(
                        "1,2,3,4,5,6,1,2,3,4,5,6,1,2,3,4,5,6,2,2,7,16,18"
                    )),
                    "threshold {threshold:?}"
                );
            }
        }
    }

    #[test]
    fn length_reads_of_locals_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Probe { public static macro function check() {
                var text = "hello";
                var items = [1, 2, 3];
                var named = {length: 7};
                var nested = {inner: items};
                return text.length + "," + items.length + "," + named.length + ","
                    + nested.inner.length;
            }}"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let mut results = Vec::new();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            results.push(
                interp
                    .call_macro_def(&def, vec![], SourceLocation::unknown())
                    .unwrap(),
            );
        }
        assert_eq!(results[0], results[1]);
        let MacroValue::String(text) = &results[0] else {
            panic!("a string, got {:?}", results[0]);
        };
        assert!(text.starts_with("5,3,") && text.ends_with(",3"), "{text}");
    }

    #[test]
    fn field_assignments_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Counter {
                public var n:Int;
                public var label:String;
                public function new() { n = 0; label = "c"; }
            }
            class Probe { public static macro function check() {
                var o = {a: 1, b: 2};
                o.a = 10;
                o.c = 3;
                o.b += 5;
                o.a *= 2;
                var seen = [];
                seen.push(o.a);
                seen.push(o.b);
                seen.push(o.c);
                var chain = (o.d = 4);
                seen.push(chain);
                var counter = new Counter();
                counter.n = 5;
                counter.n += 2;
                counter.label += "!";
                seen.push(counter.n);
                seen.push(counter.label);
                var alias = o;
                alias.a = 99;
                seen.push(o.a);
                var objs:Array<Dynamic> = [{x: 1}, {y: 0, x: 2}, new Counter(), {x: 3}];
                for (item in objs) { item.x = 7; }
                for (item in objs) seen.push(item.x);
                Reflect.deleteField(o, "a");
                o.a = 5;
                seen.push(Reflect.fields(o).join("|"));
                return seen.join(",");
            }}"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::String(Arc::from("20,7,3,4,7,c!,99,7,7,7,7,b|c|d|a")),
                    "threshold {threshold:?}"
                );
            }
        }
    }

    #[test]
    fn function_literals_share_assigned_locals_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Probe {
                static function each(items:Array<Int>, visit:Int->Void):Void {
                    for (item in items) visit(item);
                }
                static function counted(start:Int):Int {
                    var bump = function() { start++; return start; };
                    bump();
                    return bump() * 100 + start;
                }
                public static macro function check() {
                    var seen = [];
                    var found = false;
                    each([1, 2, 3], function(x) { if (x == 2) found = true; });
                    seen.push(found);
                    var count = 0;
                    var inc = function() { count++; };
                    inc();
                    inc();
                    seen.push(count);
                    count = 10;
                    inc();
                    seen.push(count);
                    var total = 0;
                    each([1, 2, 3], function(x) { total += x; });
                    total *= 2;
                    seen.push(total);
                    var run = null;
                    run = function(n:Int):Int { return n <= 1 ? 1 : n * run(n - 1); };
                    seen.push(run(5));
                    var fs = [];
                    for (i in 0...3) {
                        var n = i * 10;
                        fs.push(function() { n++; return n; });
                    }
                    seen.push(fs[0]());
                    seen.push(fs[1]());
                    seen.push(fs[2]());
                    seen.push(fs[0]());
                    seen.push(counted(5));
                    var obj = {a: 1};
                    var swap = function(o) { obj = o; };
                    obj.a = 5;
                    swap({a: 7});
                    obj.a += 1;
                    seen.push(obj.a);
                    var list = [];
                    var reset = function() { list = []; };
                    list.push(1);
                    list.push(2);
                    seen.push(list.length);
                    reset();
                    list.push(9);
                    seen.push(list.length);
                    return seen.join(",");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::String(Arc::from("true,2,11,12,120,1,11,21,2,707,8,2,1")),
                    "threshold {threshold:?}"
                );
            }
            assert_eq!(
                interp.is_compiled("Probe.check"),
                threshold.is_some(),
                "the VM should take a body whose function literals share assigned locals"
            );
        }
    }

    #[test]
    fn switch_patterns_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Probe {
                public static macro function check() {
                    var out = [];
                    for (word in ["abc", "ABC", "xyz", "q"]) {
                        out.push(switch (word) {
                            case _.toUpperCase() => "ABC": "match";
                            case _.length => 1: "short";
                            default: "other";
                        });
                    }
                    out.push(switch ("a,b") {
                        case _.split(",") => [first, second]: first + second;
                        default: "none";
                    });
                    for (n in [0, 1, 2, 3, 7]) {
                        out.push(switch (n) {
                            case 0: "zero";
                            case 1 | 2: "small";
                            case 3: "three";
                            default: "big";
                        });
                    }
                    for (s in ["+", "-", "*"]) {
                        out.push(switch (s) { case "+" | "-": "add"; case "*": "mul"; default: "?"; });
                    }
                    out.push(switch (true) { case true: "yes"; case false: "no"; });
                    var nothing = null;
                    out.push(switch (nothing) { case null: "null"; default: "value"; });
                    out.push(switch (1.5) { case 1.5: "float"; default: "other"; });
                    out.push(switch (1) { case 1.0: "equal"; default: "no"; });
                    return out.join("|");
                }
                public static macro function kinds() {
                    var out = [];
                    for (source in [macro 1 + 2, macro 5, macro a - b, macro "s", macro x]) {
                        out.push(switch (source.expr) {
                            case EBinop(OpAdd, _, _): "plus";
                            case EBinop(_, _, _): "binop";
                            case EConst(CInt(_)): "int";
                            case EConst(_): "const";
                            default: "other";
                        });
                    }
                    return out.join("|");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for (name, expected) in [
            (
                "check",
                "match|match|other|short|ab|zero|small|small|three|big|add|add|mul|yes|null|float|equal",
            ),
            ("kinds", "plus|int|binop|const|const"),
        ] {
            for threshold in [None, Some(0)] {
                let mut classes = ClassRegistry::new();
                classes.register_file(&file);
                let mut registry = MacroRegistry::new();
                registry.scan_and_register(&file, &file.filename).unwrap();
                let qualified = format!("Probe.{name}");
                let def = registry.get_macro(&qualified).unwrap().clone();
                let mut interp = MacroInterpreter::with_class_registry(
                    registry,
                    Default::default(),
                    Arc::new(classes),
                );
                interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
                for _ in 0..3 {
                    assert_eq!(
                        interp
                            .call_macro_def(&def, vec![], SourceLocation::unknown())
                            .unwrap(),
                        MacroValue::String(Arc::from(expected)),
                        "{name}, threshold {threshold:?}"
                    );
                }
                assert_eq!(
                    interp.is_compiled(&qualified),
                    threshold.is_some(),
                    "{name}: the VM should take a body whose switches use extractors"
                );
            }
        }
    }

    #[test]
    fn bare_name_comparisons_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"enum Color { Red; Green; Mix(a:Int); }
            enum Shade { Red; Dark; }
            class Probe {
                static var Plain = 5;
                static function pick(n:Int):Color {
                    return switch (n) { case 0: Color.Red; case 1: Color.Green; default: Color.Mix(n); };
                }
                public static macro function check() {
                    var out = [];
                    for (n in [0, 1, 2]) {
                        var c = pick(n);
                        out.push(c == Red ? "r" : "-");
                        out.push(c != Green ? "n" : "g");
                    }
                    var shade = Shade.Dark;
                    out.push(shade == Red ? "shade-red" : "not-red");
                    out.push(shade != Dark ? "moved" : "dark");
                    var five = 5;
                    out.push(five == Plain ? "same" : "differs");
                    var nothing = null;
                    out.push(nothing == Plain ? "same" : "differs");
                    return out.join("|");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let expected = "r|n|-|g|-|n|not-red|dark|same|differs";
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::String(Arc::from(expected)),
                    "threshold {threshold:?}"
                );
            }
            if threshold.is_some() {
                let check = interp.macro_chunk("Probe.check").unwrap();
                assert!(
                    check.code.iter().any(|insn| matches!(
                        insn,
                        crate::macro_system::bytecode::insn::Insn::HintName { .. }
                    )),
                    "the comparisons with bare names should compile"
                );
                assert!(
                    check
                        .delegated
                        .iter()
                        .all(|(_, why)| !why.contains("bare name")),
                    "{:?}",
                    check.delegated
                );
            }
        }
    }

    #[test]
    fn instance_methods_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Cursor {
                final text:String;
                var at = 0;
                var seen:Int = 0;
                var total:Float = 0.0;
                var label = "";
                public function new(text:String) { this.text = text; }
                static function twice(n:Int):Int return n * 2;
                function digit(c:Int):Bool return c >= "0".code && c <= "9".code;
                public function skip():Void {
                    while (at < text.length && text.charCodeAt(at) == " ".code) at++;
                }
                public function number():Int {
                    skip();
                    var start = at;
                    var digits = 0;
                    while (at < text.length && digit(text.charCodeAt(at))) { at++; digits++; }
                    seen += digits;
                    total += digits * 1.5;
                    this.label = label + "n";
                    if (digits == 0) return -1;
                    return Std.parseInt(text.substring(start, at));
                }
                public function report():String return at + "/" + seen + "/" + Std.int(total) + "/" + label + "/" + this.at;
                public function tick():Int { return at++ + ++at; }
                public function shadow():Int { var at = 5; at++; return at + this.at; }
                public function rest():Int { return at += 2; }
                public function doubled():Int return twice(at);
            }
            class Base {
                var n = 1;
                public function new() {}
                public function name():String return "base" + n;
                public function twice():String return name() + name();
            }
            class Child extends Base {
                public function new() { super(); }
                override public function name():String return "child" + n;
            }
            class Probe {
                public static macro function check() {
                    var c = new Cursor("  12 345  7");
                    var out = [];
                    for (i in 0...4) out.push(c.number());
                    out.push(c.report());
                    out.push(c.tick());
                    out.push(c.shadow());
                    out.push(c.rest());
                    out.push(c.doubled());
                    out.push(c.report());
                    var base = new Base();
                    var child = new Child();
                    for (i in 0...3) {
                        out.push(base.twice());
                        out.push(child.twice());
                    }
                    for (o in [base, child, child, base]) out.push(o.twice());
                    var dyn = new Base();
                    var seen = [];
                    for (round in 0...3) {
                        seen.push(dyn.twice());
                        if (round == 1) Reflect.setField(dyn, "twice", function() return "dyn");
                    }
                    out.push(seen.join(","));
                    return out.join("|");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let expected = "12|345|7|-1|11/6/9/nnnn/11|24|19|15|30|15/6/9/nnnn/15|base1base1|child1child1|base1base1|child1child1|base1base1|child1child1|base1base1|child1child1|child1child1|base1base1|base1base1,base1base1,dyn";
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::String(Arc::from(expected)),
                    "threshold {threshold:?}"
                );
            }
            for method in ["skip", "number", "report", "tick", "shadow", "rest"] {
                assert_eq!(
                    interp.method_chunk("Cursor", method).is_some(),
                    threshold.is_some(),
                    "Cursor.{method} runs as bytecode"
                );
            }
            if threshold.is_some() {
                let chunk = interp.method_chunk("Cursor", "number").unwrap();
                let native = chunk
                    .code
                    .iter()
                    .filter(|insn| {
                        matches!(
                            insn,
                            crate::macro_system::bytecode::insn::Insn::ThisName { .. }
                                | crate::macro_system::bytecode::insn::Insn::SetThisName { .. }
                                | crate::macro_system::bytecode::insn::Insn::IncDecThis { .. }
                                | crate::macro_system::bytecode::insn::Insn::SetThisField { .. }
                        )
                    })
                    .count();
                assert!(
                    native >= 8,
                    "fields are read and written natively: {native}"
                );
            }
        }
    }

    #[test]
    fn scanning_loops_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Scanner {
                final text:String;
                final items:Array<Int>;
                var at = 0;
                var f = 0.5;
                public function new(text:String, items:Array<Int>) {
                    this.text = text;
                    this.items = items;
                }
                public function count():Int {
                    var n = 0;
                    at = 0;
                    while (at < text.length) {
                        if (text.charCodeAt(at) == 97) n++;
                        at++;
                    }
                    return n;
                }
                public function letters():String {
                    var out = "";
                    at = 0;
                    while (at < text.length) {
                        out += text.charAt(at) + "-";
                        at++;
                    }
                    return out;
                }
                public function over():String {
                    at = 99;
                    return text.charAt(at) + "|" + text.charCodeAt(at) + "|" + (at >= text.length) + "|" + (at > text.length);
                }
                public function sum():Int {
                    var n = 0;
                    at = 0;
                    while (at < items.length) {
                        n += items[at];
                        at++;
                    }
                    return n;
                }
                public function mixed():String {
                    at = 1;
                    f = 1.5;
                    return (f < text.length) + "|" + (at <= text.length) + "|" + text.charAt(at) + "|" + text.charCodeAt(at);
                }
                public function steps():String {
                    at = 5;
                    var a = at++;
                    var b = ++at;
                    var c = at--;
                    var d = --at;
                    var k = 3;
                    var e = k++;
                    k--;
                    --k;
                    return [a, b, c, d, at, e, k].join(",");
                }
                public function locals(x:Int, y:Float):String {
                    var out = [];
                    out.push(x + 1);
                    out.push(x - 5);
                    out.push(x * 3);
                    out.push(x % 4);
                    out.push(x == 7);
                    out.push(x != 7);
                    out.push(x < 7);
                    out.push(x >= 7);
                    out.push(y + 1);
                    out.push(y < 2);
                    out.push(y == 2);
                    return out.join(",");
                }
            }
            class Probe {
                public static macro function check() {
                    var s = new Scanner("abcab", [1, 2, 3, 4]);
                    var out = [];
                    out.push(s.count());
                    out.push(s.letters());
                    out.push(s.over());
                    out.push(s.sum());
                    out.push(s.mixed());
                    out.push(s.steps());
                    out.push(s.locals(7, 1.5));
                    out.push(new Scanner("", []).count());
                    return out.join("/");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let mut results = Vec::new();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                let value = interp
                    .call_macro_def(&def, vec![], SourceLocation::unknown())
                    .unwrap();
                results.push((threshold, value));
            }
            if threshold.is_some() {
                use crate::macro_system::bytecode::insn::Insn;
                let chunk = interp.method_chunk("Scanner", "count").unwrap();
                let has = |wanted: fn(&Insn) -> bool| chunk.code.iter().any(wanted);
                assert!(has(|insn| matches!(insn, Insn::ThisLength { .. })));
                assert!(has(|insn| matches!(insn, Insn::ThisChar { .. })));
                assert!(has(|insn| matches!(
                    insn,
                    Insn::IncDecThis { wanted: false, .. } | Insn::IncDec { wanted: false, .. }
                )));
                let locals = interp.method_chunk("Scanner", "locals").unwrap();
                assert!(
                    locals
                        .code
                        .iter()
                        .any(|insn| matches!(insn, Insn::LocalInt { .. }))
                );
            }
        }
        let first = &results[0].1;
        for (threshold, value) in &results {
            assert_eq!(value, first, "threshold {threshold:?}");
        }
        let MacroValue::String(text) = first else {
            panic!("a string: {first:?}")
        };
        let fields: Vec<&str> = text.split('/').collect();
        assert_eq!(fields[0], "2");
        assert_eq!(fields[1], "a-b-c-a-b-");
        assert_eq!(fields[3], "10");
        assert_eq!(fields[5], "5,7,7,5,5,3,2");
        assert_eq!(fields[7], "0");
    }

    #[test]
    fn nullable_and_void_hints_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Hints {
                var kept:Array<String> = [];
                public function new() {}
                public function name(n:String):Null<String> {
                    return n == "" ? null : n + "!";
                }
                public function scale(n:Null<Int>):Null<Float> {
                    return n == null ? null : n * 1.5;
                }
                public function same(v:Int):Null<Int> {
                    return v;
                }
                public function widen(v:Null<Float>):Null<Float> {
                    return v;
                }
                public function note(text:String):Void {
                    kept.push(text);
                }
                public function noted():String {
                    return kept.join("+");
                }
            }
            class Probe {
                public static macro function check() {
                    var hints = new Hints();
                    var base = 10;
                    function fact(n:Int):Int return n <= 1 ? 1 : n * fact(n - 1);
                    function climb(depth:Int):Int {
                        return depth == 0 ? base : climb(depth - 1) + 1;
                    }
                    var out = [];
                    for (round in 0...3) {
                        out.push(hints.name("a"));
                        out.push(hints.name("") == null);
                        out.push(hints.scale(4));
                        out.push(hints.scale(null) == null);
                        out.push(hints.same(3));
                        out.push(hints.widen(2));
                        hints.note("n" + round);
                    }
                    out.push(hints.noted());
                    out.push(fact(5));
                    out.push(climb(3));
                    return out.join("/");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let mut results = Vec::new();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                let value = interp
                    .call_macro_def(&def, vec![], SourceLocation::unknown())
                    .unwrap();
                results.push((threshold, value));
            }
        }
        let first = &results[0].1;
        for (threshold, value) in &results {
            assert_eq!(value, first, "threshold {threshold:?}");
        }
        let MacroValue::String(text) = first else {
            panic!("a string: {first:?}")
        };
        let fields: Vec<&str> = text.split('/').collect();
        assert_eq!(fields.len(), 3 * 6 + 3, "{text}");
        assert_eq!(fields[0], "a!");
        assert_eq!(fields[1], "true");
        assert_eq!(fields[3], "true");
        assert_eq!(fields[18], "n0+n1+n2");
        assert_eq!(fields[19], "120");
        assert_eq!(fields[20], "13");
    }

    #[test]
    fn speculations_agree_with_the_sequential_run_or_decline() {
        let file = parser::rd::rd_parse(
            r#"class Work {
                static var table = [1, 2, 3];
                static var counter = 0;
                public static macro function pure(n:Int) {
                    var out = [];
                    for (i in 0...n) out.push(i * i);
                    var total = 0;
                    for (v in out) total += v;
                    var named = {sum: total, size: out.length};
                    named.size += 1;
                    return named.sum + "/" + named.size;
                }
                public static macro function reads() {
                    return table.length + counter;
                }
                public static macro function pushes() {
                    table.push(9);
                    return table.length;
                }
                public static macro function counts() {
                    counter = counter + 1;
                    return counter;
                }
                public static macro function tracing() {
                    trace("seen");
                    return 1;
                }
                public static macro function clock() {
                    return Sys.time() > 0 ? 1 : 0;
                }
            }"#,
            "Work.hx",
            false,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, &file.filename).unwrap();
        let def = |name: &str| registry.get_macro(&format!("Work.{name}")).unwrap().clone();
        let mut main = MacroInterpreter::with_class_registry(
            registry.clone(),
            Default::default(),
            Arc::new(classes),
        );
        let call = |interp: &mut MacroInterpreter, name: &str, args: Vec<MacroValue>| {
            interp.call_macro_def(&def(name), args, SourceLocation::unknown())
        };
        // Statics are initialised by the first sequential read.
        let reads = call(&mut main, "reads", vec![]).unwrap();
        let expected = call(&mut main, "pure", vec![MacroValue::Int(10)]).unwrap();
        let seed = main.seed();
        let outcomes: Vec<Vec<Option<MacroValue>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|_| {
                    let seed = &seed;
                    let call = &call;
                    std::thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn_scoped(scope, move || {
                            let mut worker = seed.interpreter();
                            let mut out = Vec::new();
                            for (name, args) in [
                                ("pure", vec![MacroValue::Int(10)]),
                                ("reads", vec![]),
                                ("pushes", vec![]),
                                ("counts", vec![]),
                                ("tracing", vec![]),
                                ("clock", vec![]),
                                ("pure", vec![MacroValue::Int(10)]),
                            ] {
                                out.push(worker.speculate(|worker| call(worker, name, args)));
                            }
                            out
                        })
                        .unwrap()
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        for outcome in &outcomes {
            assert_eq!(outcome[0].as_ref(), Some(&expected), "pure");
            assert_eq!(outcome[1].as_ref(), Some(&reads), "reads a static");
            assert!(outcome[2].is_none(), "writes a static container");
            assert!(outcome[3].is_none(), "writes a static variable");
            assert!(outcome[4].is_none(), "traces");
            assert!(outcome[5].is_none(), "reads the clock");
            assert_eq!(outcome[6].as_ref(), Some(&expected), "pure after a refusal");
        }
        // Nothing a worker tried reached the program.
        assert_eq!(call(&mut main, "reads", vec![]).unwrap(), reads);
        assert_eq!(
            call(&mut main, "pushes", vec![]).unwrap(),
            MacroValue::Int(4)
        );
    }

    #[test]
    fn maps_agree_across_thread_counts() {
        let file = parser::rd::rd_parse(
            r#"class Maps {
                static function weigh(n:Int):Int {
                    var total = 0;
                    for (i in 0...(n % 7) + 3) total += i * n;
                    return total;
                }
                public static macro function pure(n:Int) {
                    var base = 5;
                    return [for (i in 0...n) i].map(x -> weigh(x) + base).join(",");
                }
                public static macro function keeps(n:Int) {
                    return [for (i in 0...n) i].filter(x -> weigh(x) % 3 == 0).join(",");
                }
                public static macro function logs(n:Int) {
                    var log = [];
                    var out = [for (i in 0...n) i].map(x -> {
                        if (x % 40 == 39) log.push(x);
                        return x + 1;
                    });
                    return out.join(",") + "|" + log.join(",");
                }
                public static macro function counts(n:Int) {
                    var total = 0;
                    var out = [for (i in 0...n) i].map(x -> {
                        total += x;
                        return total;
                    });
                    return out.join(",") + "|" + total;
                }
                public static macro function throws(n:Int) {
                    return [for (i in 0...n) i].map(x -> {
                        if (x == 77) throw "boom at " + x;
                        return weigh(x);
                    }).join(",");
                }
            }"#,
            "Maps.hx",
            false,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let classes = Arc::new(classes);
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, &file.filename).unwrap();
        let run = |threads: usize, name: &str, n: i64| {
            let def = registry.get_macro(&format!("Maps.{name}")).unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry.clone(),
                Default::default(),
                Arc::clone(&classes),
            );
            interp.parallel = crate::macro_system::parallel::Policy {
                threads,
                minimum: 1,
                worth: std::time::Duration::ZERO,
            };
            interp
                .call_macro_def(&def, vec![MacroValue::Int(n)], SourceLocation::unknown())
                .map_err(|error| error.to_string())
        };
        let accepted = || crate::macro_system::parallel::counts().1;
        for name in ["pure", "keeps", "logs", "counts", "throws"] {
            for n in [3, 40, 200] {
                let sequential = run(1, name, n);
                for threads in [2, 4] {
                    assert_eq!(run(threads, name, n), sequential, "{name} {n} on {threads}");
                }
            }
        }
        let before = accepted();
        run(4, "pure", 200).unwrap();
        assert!(accepted() > before, "a pure map runs on the workers");
        assert!(run(1, "throws", 200).is_err());
        let log = run(4, "logs", 200).unwrap().to_display_string();
        assert!(log.ends_with("|39,79,119,159,199"), "{log}");
        assert!(
            run(4, "counts", 200)
                .unwrap()
                .to_display_string()
                .ends_with("|19900")
        );
    }

    /// Whether the environment compiles a macro body to bytecode on its first
    /// call. Its loops then run in the VM, which does not take them to workers.
    fn compiled_on_first_call() -> bool {
        MacroInterpreter::make_vm_and_scheduler()
            .1
            .is_some_and(|scheduler| scheduler.threshold == 0)
    }

    #[test]
    fn loops_agree_across_thread_counts() {
        let file = parser::rd::rd_parse(
            r#"class Loops {
                static var table = [3, 1, 4, 1, 5, 9, 2, 6];
                static function weigh(n:Int):Int {
                    var total = 0;
                    for (i in 0...(n % 7) + 3) total += i * n;
                    return total;
                }
                public static macro function pushes(n:Int) {
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        out.push(weigh(i) + table[i % 8]);
                    }
                    return out.join(",");
                }
                public static macro function dedupe(n:Int) {
                    var seen = new Map<String, Int>();
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        var key = "k" + (weigh(i) % 11);
                        if (seen.exists(key)) {
                            out.push("dup" + i + ":" + seen.get(key));
                        } else {
                            seen.set(key, i);
                            out.push(key);
                        }
                    }
                    return out.join(",") + "|" + [for (k in seen.keys()) k].join(",");
                }
                public static macro function counts(n:Int) {
                    var total = 0;
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        total += weigh(i);
                        out.push(total);
                    }
                    return out.join(",") + "|" + total;
                }
                public static macro function breaks(n:Int) {
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        if (i == 77) break;
                        if (i % 3 == 0) continue;
                        out.push(weigh(i));
                    }
                    return out.join(",");
                }
                public static macro function throws(n:Int) {
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        if (i == 77) throw "boom at " + i;
                        out.push(weigh(i));
                    }
                    return out.join(",");
                }
                public static macro function reads(n:Int) {
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        out.push(i);
                        if (out.length % 25 == 0) out.push(-1);
                        var length = out.push(weigh(i));
                        if (i % 40 == 39) out.push(length);
                    }
                    return out.join(",");
                }
                public static macro function nested(n:Int) {
                    var out = [];
                    for (i in [for (k in 0...n) k]) {
                        var row = [];
                        for (j in 0...3) row.push(weigh(i + j));
                        out.push(row.join("+"));
                    }
                    return out.join(",");
                }
                public static macro function styles(n:Int) {
                    var out = [];
                    var base = new Style();
                    for (i in [for (k in 0...n) k]) {
                        var made = base.copy();
                        made.width = weigh(i);
                        out.push(made.fill + made.width);
                    }
                    return out.join(",");
                }
                public static macro function updates(n:Int) {
                    var items = [for (k in 0...n) {name: "n" + k, size: k}];
                    for (item in items) {
                        item.size = weigh(item.size) + item.size;
                    }
                    return [for (item in items) item.name + ":" + item.size].join(",");
                }
                public static macro function grows(n:Int) {
                    var queue = [for (k in 0...n) k];
                    var out = [];
                    for (i in queue) {
                        out.push(weigh(i));
                        if (i < 20) queue.push(i + 1000);
                    }
                    return out.join(",");
                }
            }
            class Style {
                public var fill = "none";
                public var width = 1;
                public function new() {}
                public function copy():Style {
                    var s = new Style();
                    s.fill = fill;
                    s.width = width;
                    return s;
                }
            }"#,
            "Loops.hx",
            false,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let classes = Arc::new(classes);
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, &file.filename).unwrap();
        let run = |threads: usize, name: &str, n: i64| {
            let def = registry
                .get_macro(&format!("Loops.{name}"))
                .unwrap()
                .clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry.clone(),
                Default::default(),
                Arc::clone(&classes),
            );
            interp.parallel = crate::macro_system::parallel::Policy {
                threads,
                minimum: 1,
                worth: std::time::Duration::ZERO,
            };
            interp
                .call_macro_def(&def, vec![MacroValue::Int(n)], SourceLocation::unknown())
                .map(|value| value.to_display_string())
                .map_err(|error| error.to_string())
        };
        let taken = || crate::macro_system::parallel::counts().1;
        let walked = !compiled_on_first_call();
        for name in [
            "pushes", "dedupe", "counts", "breaks", "throws", "reads", "nested", "styles",
            "updates", "grows",
        ] {
            for n in [3, 40, 200] {
                let sequential = run(1, name, n);
                for threads in [2, 4] {
                    assert_eq!(run(threads, name, n), sequential, "{name} {n} on {threads}");
                }
            }
        }
        // A busy machine can leave the workers behind, and the loop then runs
        // here; a loop they refuse is refused on every attempt.
        let on_workers = |name: &str, least: usize| {
            !walked
                || (0..50).any(|attempt| {
                    if attempt > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    let before = taken();
                    run(4, name, 200).unwrap();
                    taken() > before + least
                })
        };
        assert!(
            on_workers("pushes", 0),
            "a loop that only pushes runs on the workers"
        );
        assert!(
            on_workers("dedupe", 0),
            "a loop that asks a map about each key runs on the workers"
        );
        assert!(
            on_workers("styles", 100),
            "a loop that copies an object and sets fields runs on the workers: {:?}",
            crate::macro_system::parallel::reasons()
        );
        assert!(
            on_workers("updates", 100),
            "a loop that updates each item in place runs on the workers: {:?}",
            crate::macro_system::parallel::reasons()
        );
        assert!(run(1, "throws", 200).is_err());
    }

    /// A pass abandoned for running late unwinds out of the thread that commits
    /// a parallel loop; the workers have to stop for that thread to leave.
    #[test]
    fn a_pass_abandoned_inside_a_parallel_loop_does_not_wait_for_its_workers() {
        let file = parser::rd::rd_parse(
            r#"class Late {
                static function weigh(n:Int):Int {
                    var total = 0;
                    for (i in 0...(n % 7) + 3) total += i * n;
                    return total;
                }
                public static macro function pushes(items:Array<Int>) {
                    var out = [];
                    for (i in items) out.push(weigh(i));
                    return out.join(",");
                }
            }"#,
            "Late.hx",
            false,
            false,
        )
        .unwrap();
        let mut classes = ClassRegistry::new();
        classes.register_file(&file);
        let classes = Arc::new(classes);
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, &file.filename).unwrap();
        let def = registry.get_macro("Late.pushes").unwrap().clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::clone(&classes),
            );
            interp.parallel = crate::macro_system::parallel::Policy {
                threads: 4,
                minimum: 1,
                worth: std::time::Duration::ZERO,
            };
            let _late = crate::macro_system::budget::abandon_after(std::time::Duration::ZERO);
            let items = MacroValue::array((0..5000).map(MacroValue::Int).collect());
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                interp.call_macro_def(&def, vec![items], SourceLocation::unknown())
            }));
            let _ = sender.send(
                matches!(&outcome, Err(payload) if payload.is::<crate::macro_system::budget::Abandoned>()),
            );
        });
        let abandoned = receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the abandoned pass left its loop");
        assert!(abandoned || compiled_on_first_call());
    }

    /// Loop bodies put together at random from statements that read and write
    /// the outer arrays, maps and variables, push, throw, break, continue and
    /// trace, run at one thread and at several. The results, the traces and the
    /// statics have to be the same for every program.
    #[test]
    fn random_loop_bodies_agree_across_thread_counts() {
        struct Random(u64);
        impl Random {
            fn next(&mut self, below: u64) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0 % below
            }
        }
        let statement = |random: &mut Random, unique: usize| -> String {
            let p = 2 + random.next(11);
            let r = random.next(p);
            let k = random.next(50);
            let q = 1 + random.next(3);
            let u = unique;
            match random.next(24) {
                0 => format!("out.push(weigh(i) + {k});"),
                1 => format!("other.push(\"o\" + i);"),
                2 => format!("if (i % {p} == {r}) out.push(i);"),
                3 => format!("if (i % {} == {r}) continue;", p + 20),
                4 => format!("if (i % {} == {r}) break;", p + 40),
                5 => format!("if (i % {} == {r}) throw \"e\" + i;", p + 60),
                6 => format!("total += i % {p};"),
                7 => format!("total = total + weigh(i) % 5;"),
                8 => "tick++;".to_string(),
                9 => "counter++;".to_string(),
                10 => format!("var l{u} = out.length; out.push(l{u});"),
                11 => format!("var m{u} = seen.exists(\"k\" + (i % {p})); out.push(m{u});"),
                12 => {
                    format!("if (!seen.exists(\"k\" + (i % {p}))) seen.set(\"k\" + (i % {p}), i);")
                }
                13 => format!("var g{u} = seen.get(\"k\" + (i % {p})); out.push(g{u});"),
                14 => format!("for (j in 0...{q}) out.push(i * 10 + j);"),
                15 => format!(
                    "var o{u} = {{a: i, b: [i]}}; o{u}.b.push(weigh(i)); out.push(o{u}.b.length);"
                ),
                16 => "out.push(table[(i * 3) % 8]);".to_string(),
                17 => "trace(\"t\" + i);".to_string(),
                18 => {
                    format!("{{ var s{u} = 0; for (j in 0...(i % 4)) s{u} += j; out.push(s{u}); }}")
                }
                19 => format!("var n{u} = out.push(i);"),
                20 => "out.push(out.length);".to_string(),
                21 => format!("seen.set(\"s\" + (i % {p}), weigh(i));"),
                22 => format!(
                    "if (i % {p} == {r}) {{ out.push(i); other.push(i); }} else other.push(-i);"
                ),
                _ => format!(
                    "if (seen.exists(\"s\" + (i % {p}))) out.push(seen.get(\"s\" + (i % {p})));"
                ),
            }
        };
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mut programs = 0;
        let mut taken_any = 0;
        for program in 0..300 {
            let statements = 2 + random.next(5) as usize;
            let body: String = (0..statements)
                .map(|index| statement(&mut random, program * 10 + index))
                .collect::<Vec<_>>()
                .join("\n                        ");
            let source = format!(
                r#"class Fuzz {{
                static var table = [3, 1, 4, 1, 5, 9, 2, 6];
                static var counter = 0;
                static function weigh(n:Int):Int {{
                    var total = 0;
                    for (i in 0...(n % 7) + 3) total += i * n;
                    return total;
                }}
                public static macro function run(n:Int) {{
                    var out = [];
                    var other = [];
                    var total = 0;
                    var tick = 0;
                    var seen = new Map<String, Int>();
                    for (i in [for (k in 0...n) k]) {{
                        {body}
                    }}
                    return out.join(",") + "|" + other.join(",") + "|" + total + "|" + tick + "|" + counter
                        + "|" + [for (key in seen.keys()) key + "=" + seen.get(key)].join(",");
                }}
            }}"#
            );
            let file = parser::rd::rd_parse(&source, "Fuzz.hx", false, false).unwrap();
            let run = |threads: usize, n: i64| {
                let mut classes = ClassRegistry::new();
                classes.register_file(&file);
                let mut registry = MacroRegistry::new();
                registry.scan_and_register(&file, &file.filename).unwrap();
                let def = registry.get_macro("Fuzz.run").unwrap().clone();
                let classes = Arc::new(classes);
                let mut interp = MacroInterpreter::with_class_registry(
                    registry,
                    Default::default(),
                    Arc::clone(&classes),
                );
                interp.parallel = crate::macro_system::parallel::Policy {
                    threads,
                    minimum: 1,
                    worth: std::time::Duration::ZERO,
                };
                let value = interp
                    .call_macro_def(&def, vec![MacroValue::Int(n)], SourceLocation::unknown())
                    .map(|value| value.to_display_string())
                    .map_err(|error| error.to_string());
                (value, interp.trace_output.clone())
            };
            let before = crate::macro_system::parallel::counts().1;
            for n in [6, 90] {
                let sequential = run(1, n);
                for threads in [2, 4] {
                    assert_eq!(
                        run(threads, n),
                        sequential,
                        "program {program} with n={n} on {threads} threads:\n{source}"
                    );
                }
            }
            programs += 1;
            if crate::macro_system::parallel::counts().1 > before {
                taken_any += 1;
            }
        }
        eprintln!(
            "loop fuzz: {taken_any} of {programs} programs took iterations from workers; {:?}",
            crate::macro_system::parallel::counts()
        );
        assert!(
            compiled_on_first_call() || taken_any > programs / 10,
            "only {taken_any} of {programs} programs ran an iteration on a worker"
        );
    }

    #[test]
    fn conditions_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Conds {
                public var hits = 0;
                public function new() {}
                function tick(value:Bool):Bool {
                    hits++;
                    return value;
                }
                public function classify(c:Int):String {
                    var out = "";
                    if (c == " ".code || c == "\t".code || c == 0x0C) out += "w";
                    else if (c >= "0".code && c <= "9".code) out += "d";
                    else if (!(c < 65) && c != 91 || c == 95) out += "a";
                    else out += "?";
                    return out;
                }
                public function scan(text:String):String {
                    var out = "";
                    var i = 0;
                    while (i < text.length && !(text.charCodeAt(i) == "!".code)) {
                        out += classify(text.charCodeAt(i));
                        i++;
                    }
                    return out;
                }
                public function lazy():String {
                    hits = 0;
                    var a = tick(true) || tick(false);
                    if (tick(false) && tick(true)) hits += 100;
                    if (tick(true) || tick(true)) hits += 10;
                    if (!tick(false) && (tick(true) || tick(false))) hits += 1000;
                    return (a ? "y" : "n") + "," + hits;
                }
                public function numbers(x:Float, n:Null<Bool>):String {
                    var out = [];
                    var k = 3;
                    if (x < 2) out.push("lt");
                    if (x == 2) out.push("eq");
                    if (k == 3 && x >= 2) out.push("both");
                    if (n != null && n) out.push("n");
                    var t = k > 2 && x > 1 ? "T" : "F";
                    out.push(t);
                    do {
                        k--;
                    } while (k > 0 && k != 1);
                    out.push(k);
                    return out.join(",");
                }
            }
            class Probe {
                public static macro function check() {
                    var conds = new Conds();
                    var out = [];
                    out.push(conds.scan("ab 12_!zz"));
                    out.push(conds.lazy());
                    out.push(conds.numbers(1.5, null));
                    out.push(conds.numbers(2, true));
                    out.push(conds.numbers(3.5, false));
                    return out.join("/");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let mut results = Vec::new();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                let value = interp
                    .call_macro_def(&def, vec![], SourceLocation::unknown())
                    .unwrap();
                results.push((threshold, value));
            }
            if threshold.is_some() {
                use crate::macro_system::bytecode::insn::Insn;
                let classify = interp.method_chunk("Conds", "classify").unwrap();
                assert!(
                    classify
                        .code
                        .iter()
                        .any(|insn| matches!(insn, Insn::LocalIntJump { .. }))
                );
                assert!(
                    !classify
                        .code
                        .iter()
                        .any(|insn| matches!(insn, Insn::AndShort(_) | Insn::OrShort(_)))
                );
                let scan = interp.method_chunk("Conds", "scan").unwrap();
                assert!(
                    scan.code
                        .iter()
                        .any(|insn| matches!(insn, Insn::JumpIfTrue(_)))
                );
            }
        }
        let first = &results[0].1;
        for (threshold, value) in &results {
            assert_eq!(value, first, "threshold {threshold:?}");
        }
        let MacroValue::String(text) = first else {
            panic!("a string: {first:?}")
        };
        let fields: Vec<&str> = text.split('/').collect();
        assert_eq!(fields[0], "aawdda");
        assert_eq!(fields[1], "y,1015");
        assert_eq!(fields[2], "lt,T,1");
        assert_eq!(fields[3], "eq,both,n,T,1");
        assert_eq!(fields[4], "both,T,1");
    }

    #[test]
    fn inline_helpers_agree_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Reader {
                final text:String;
                var at = 0;
                public function new(text:String) { this.text = text; }
                static inline function isDigit(c:Int):Bool return c >= "0".code && c <= "9".code;
                public function digits():Int {
                    var n = 0;
                    while (at < text.length && isDigit(text.charCodeAt(at))) { at++; n++; }
                    return n;
                }
            }
            class Probe {
                static var base = 100;
                static inline function digit(c:Int):Bool return c >= "0".code && c <= "9".code;
                static inline function twice(n:Int):Int return n * 2;
                static inline function both(a:Int, b:Int):Int return twice(a) + twice(b);
                static inline function sub(a:Int, b:Int):Int return a - b;
                static inline function plusBase(n:Int):Int return n + base;
                static inline function addTo(base:Int):Int return base + 1;
                static inline function half(n:Float):Int return Std.int(n / 2);
                public static macro function check() {
                    var out = [];
                    var n = 5;
                    var a = 3;
                    var b = 4;
                    out.push(twice(n));
                    out.push(both(a, b));
                    out.push(sub(b, a));
                    out.push(sub(a, b));
                    var base = 1;
                    out.push(plusBase(base));
                    out.push(half(9));
                    var count = 0;
                    for (i in 0..."a1b22c".length) if (digit("a1b22c".charCodeAt(i))) count++;
                    out.push(count);
                    var c = 7;
                    out.push(sub(c, 1));
                    out.push(twice(c) + c);
                    var x = 10;
                    out.push(sub(sub(x, 1), sub(2, 1)));
                    var k = 0;
                    out.push(twice(k++) + twice(k++));
                    out.push(k);
                    out.push(addTo(5));
                    out.push(new Reader("123ab").digits());
                    return out.join("|");
                }
            }"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        let expected = "10|14|1|-1|101|4|3|6|21|8|2|2|6|3";
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::String(Arc::from(expected)),
                    "threshold {threshold:?}"
                );
            }
            if threshold.is_none() {
                continue;
            }
            let called = |chunk: &crate::macro_system::bytecode::Chunk| -> Vec<String> {
                chunk
                    .code
                    .iter()
                    .filter_map(|insn| match insn {
                        crate::macro_system::bytecode::insn::Insn::CallHost { callee, .. } => {
                            match &chunk.exprs[*callee as usize].kind {
                                ExprKind::Ident(name) => Some(name.clone()),
                                _ => None,
                            }
                        }
                        _ => None,
                    })
                    .collect()
            };
            let check = interp.macro_chunk("Probe.check").unwrap();
            let mut left = called(&check);
            left.sort();
            assert_eq!(
                left,
                ["plusBase"],
                "the helpers that read nothing but their parameters are expanded"
            );
            let digits = interp.method_chunk("Reader", "digits").unwrap();
            assert!(
                called(&digits).is_empty(),
                "a static helper is expanded in a method: {:?}",
                called(&digits)
            );
        }
    }

    #[test]
    fn object_fields_keep_insertion_order_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Probe { public static macro function check() {
                var o = {zeta: 1, alpha: 2, mid: 3, b: 4, a: 5};
                var listed = Reflect.fields(o).join(",");
                if (listed != "zeta,alpha,mid,b,a") throw "literal " + listed;
                Reflect.setField(o, "alpha", 9);
                Reflect.deleteField(o, "mid");
                Reflect.setField(o, "mid", 7);
                Reflect.setField(o, "extra", 0);
                listed = Reflect.fields(o).join(",");
                if (listed != "zeta,alpha,b,a,mid,extra") throw "edited " + listed;
                var text = Std.string(o);
                if (text != "{zeta: 1, alpha: 9, b: 4, a: 5, mid: 7, extra: 0}") throw text;
                return true;
            }}"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::Bool(true),
                    "threshold {threshold:?}"
                );
            }
        }
    }

    #[test]
    fn listings_of_a_class_instance_leave_out_its_internal_entries() {
        let file = parser::rd::rd_parse(
            r#"class Shape {
                public var zeta:Int; public var alpha:Int; var mid:Int;
                public function new() { zeta = 1; alpha = 2; mid = 3; }
            }
            class Probe { public static macro function check() {
                var s = new Shape();
                var listed = Reflect.fields(s).join(",");
                if (listed != "zeta,alpha,mid") throw "fields " + listed;
                if (Reflect.field(s, "alpha") != 2) throw "field";
                var json = haxe.Json.stringify(s);
                if (json != "{\"zeta\":1,\"alpha\":2,\"mid\":3}") throw "json " + json;
                var text = Std.string(s);
                if (text.indexOf("__") != -1) throw "string " + text;
                var keys = [];
                for (name in s) keys.push(name);
                if (keys.join(",") != "zeta,alpha,mid") throw "for " + keys.join(",");
                var pairs = [for (name => value in s) name + "=" + value];
                if (pairs.join(",") != "zeta=1,alpha=2,mid=3") throw "pairs " + pairs.join(",");
                var code = haxe.macro.ExprTools.toString(macro $v{s});
                if (code.indexOf("__") != -1) throw "code " + code;
                var copy = Reflect.copy(s);
                if (Reflect.fields(copy).join(",") != "zeta,alpha,mid") throw "copy";
                return true;
            }}"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::Bool(true),
                    "threshold {threshold:?}"
                );
            }
        }
    }

    #[test]
    fn a_literal_naming_a_field_twice_keeps_one_field_on_both_engines() {
        let file = parser::rd::rd_parse(
            r#"class Probe { public static macro function check() {
                var o = {a: 1, b: 2, a: 3};
                var listed = Reflect.fields(o).join(",");
                if (listed != "a,b" || o.a != 3 || o.b != 2) throw "twice " + listed + o.a;
                var empty = {};
                Reflect.setField(empty, "late", 1);
                if (Reflect.fields(empty).join(",") != "late") throw "empty";
                return true;
            }}"#,
            "Probe.hx",
            false,
            false,
        )
        .unwrap();
        for threshold in [None, Some(0)] {
            let mut classes = ClassRegistry::new();
            classes.register_file(&file);
            let mut registry = MacroRegistry::new();
            registry.scan_and_register(&file, &file.filename).unwrap();
            let def = registry.get_macro("Probe.check").unwrap().clone();
            let mut interp = MacroInterpreter::with_class_registry(
                registry,
                Default::default(),
                Arc::new(classes),
            );
            interp.scheduler = threshold.map(|threshold| MorselScheduler { threshold });
            for _ in 0..3 {
                assert_eq!(
                    interp
                        .call_macro_def(&def, vec![], SourceLocation::unknown())
                        .unwrap(),
                    MacroValue::Bool(true),
                    "threshold {threshold:?}"
                );
            }
        }
    }

    #[test]
    fn test_literal_eval() {
        assert_eq!(eval("return 42;").unwrap(), MacroValue::Int(42));
        assert_eq!(
            eval("return \"hello\";").unwrap(),
            MacroValue::from_str("hello")
        );
        assert_eq!(eval("return true;").unwrap(), MacroValue::Bool(true));
        assert_eq!(eval("return null;").unwrap(), MacroValue::Null);
    }

    #[test]
    fn expr_tools_walk_grouped_declarations_once() {
        for method in ["map", "iter"] {
            let source = format!(
                r#"
                var visits = 0;
                function walk(e) {{
                    if (++visits > 20) throw "expression walk did not terminate";
                    return haxe.macro.ExprTools.{method}(e, walk);
                }}
                var original = macro {{ var a = 1, b = 2; return a + b; }};
                var result = walk(original);
                if ("{method}" == "map") {{
                    var before = haxe.macro.Context.getPosInfos(original.pos);
                    var after = haxe.macro.Context.getPosInfos(result.pos);
                    if (before.file != after.file || before.min != after.min || before.max != after.max)
                        throw "position changed";
                    switch result.expr {{
                        case EBlock(items):
                            switch items[0].expr {{
                                case EVars(vars):
                                    if (vars.length != 2) throw "declaration split";
                                case _: throw "declaration wrapped";
                            }}
                        case _: throw "block lost";
                    }}
                }}
                return visits;
                "#
            );
            assert_eq!(eval(&source).unwrap(), MacroValue::Int(8), "{method}");
        }
    }

    #[test]
    fn constructor_splices_evaluate_complex_payloads() {
        let value = eval(
            r#"var text = "hello";
               return macro new Result($v{text.toUpperCase()}, $v{text.length});"#,
        )
        .unwrap();
        let MacroValue::Expr(expression) = value else {
            panic!("expected a quoted expression");
        };
        let expression = expression.read();
        let ExprKind::New { args, .. } = &expression.kind else {
            panic!("expected a constructor expression");
        };
        assert!(matches!(&args[0].kind, ExprKind::String(value) if value == "HELLO"));
        assert!(matches!(args[1].kind, ExprKind::Int(5)));
    }

    #[test]
    fn test_arithmetic() {
        assert_eq!(eval("return 2 + 3;").unwrap(), MacroValue::Int(5));
        assert_eq!(eval("return 10 - 4;").unwrap(), MacroValue::Int(6));
        assert_eq!(eval("return 3 * 7;").unwrap(), MacroValue::Int(21));
        assert_eq!(eval("return 15 / 3;").unwrap(), MacroValue::Int(5));
        assert_eq!(eval("return 10 % 3;").unwrap(), MacroValue::Int(1));
    }

    #[test]
    fn test_string_concat() {
        assert_eq!(
            eval("return \"hello\" + \" world\";").unwrap(),
            MacroValue::from_str("hello world")
        );
    }

    #[test]
    fn test_comparison() {
        assert_eq!(eval("return 1 < 2;").unwrap(), MacroValue::Bool(true));
        assert_eq!(eval("return 2 > 1;").unwrap(), MacroValue::Bool(true));
        assert_eq!(eval("return 1 == 1;").unwrap(), MacroValue::Bool(true));
        assert_eq!(eval("return 1 != 2;").unwrap(), MacroValue::Bool(true));
    }

    #[test]
    fn test_variable_declaration() {
        assert_eq!(eval("var x = 42; return x;").unwrap(), MacroValue::Int(42));
    }

    #[test]
    fn test_if_else() {
        assert_eq!(
            eval("if (true) return 1; else return 2;").unwrap(),
            MacroValue::Int(1)
        );
        assert_eq!(
            eval("if (false) return 1; else return 2;").unwrap(),
            MacroValue::Int(2)
        );
    }

    #[test]
    fn test_while_loop() {
        assert_eq!(
            eval("var x = 0; while (x < 5) { x = x + 1; } return x;").unwrap(),
            MacroValue::Int(5)
        );
    }

    // Phase 5 regression guards.
    //
    // Before Phase 5, `apply_unary_op` computed `i+1` for `PostIncr` but
    // dropped the result (never writing it back through the lvalue), so
    // `x++` was a no-op. This silently broke any macro using `while (i<n) i++`
    // — including tink.Json.parseValue, which recursed to the stack-limit
    // trying to advance past `[`.
    //
    // Bytecode VM does this correctly; tree-walker runs first until the
    // tiering threshold, so the bug only hits slow-path macros.
    #[test]
    fn test_post_increment_ident() {
        assert_eq!(
            eval("var x = 5; var old = x++; return old + x * 10;").unwrap(),
            MacroValue::Int(5 + 6 * 10)
        );
    }

    #[test]
    fn test_pre_increment_ident() {
        assert_eq!(
            eval("var x = 5; var new_ = ++x; return new_ + x * 10;").unwrap(),
            MacroValue::Int(6 + 6 * 10)
        );
    }

    #[test]
    fn test_post_decrement_ident() {
        assert_eq!(
            eval("var x = 5; var old = x--; return old + x * 10;").unwrap(),
            MacroValue::Int(5 + 4 * 10)
        );
    }

    #[test]
    fn test_pre_decrement_ident() {
        assert_eq!(
            eval("var x = 5; var new_ = --x; return new_ + x * 10;").unwrap(),
            MacroValue::Int(4 + 4 * 10)
        );
    }

    /// The canonical failing loop from tink.Json.parseValue — this would
    /// recurse infinitely before Phase 5 because `i++` was a no-op.
    #[test]
    fn test_while_loop_with_increment_terminates() {
        assert_eq!(
            eval("var i = 0; while (i < 10) i++; return i;").unwrap(),
            MacroValue::Int(10)
        );
    }

    #[test]
    fn test_increment_keeps_type() {
        // Int stays Int, Float stays Float — no promotion.
        assert!(matches!(
            eval("var x = 0; x++; return x;").unwrap(),
            MacroValue::Int(1)
        ));
        assert!(matches!(
            eval("var x = 0.5; x++; return x;").unwrap(),
            MacroValue::Float(f) if (f - 1.5).abs() < 1e-9
        ));
    }

    #[test]
    fn test_increment_object_field() {
        assert_eq!(
            eval("var obj = { count: 10 }; obj.count++; return obj.count;").unwrap(),
            MacroValue::Int(11)
        );
    }

    #[test]
    fn test_pre_increment_object_field_returns_new() {
        assert_eq!(
            eval("var obj = { count: 10 }; var n = ++obj.count; return n;").unwrap(),
            MacroValue::Int(11)
        );
    }

    #[test]
    fn test_post_increment_array_element() {
        assert_eq!(
            eval("var arr = [10, 20, 30]; arr[1]++; return arr[1];").unwrap(),
            MacroValue::Int(21)
        );
    }

    #[test]
    fn test_post_increment_array_element_returns_old() {
        assert_eq!(
            eval("var arr = [10, 20, 30]; var old = arr[1]++; return old;").unwrap(),
            MacroValue::Int(20)
        );
    }

    /// Regression guard for the JSON parsing bug fixes (substr/substring,
    /// eval_block scope leak, field-access unwrap).

    /// `String.substr(pos, len)` and `String.substring(start, end)` must
    /// be different. Treating them identically caused
    /// `s.substr(pos, 4) == "true"` to silently fail every keyword check
    /// in tink.Json — substr returned 3 chars instead of 4.
    #[test]
    fn test_string_substr_length_argument() {
        // substr(start, len) — len characters starting at start.
        assert_eq!(
            eval("return \"abcdefgh\".substr(1, 4);").unwrap(),
            MacroValue::from_str("bcde")
        );
        // substr with no length — to end of string.
        assert_eq!(
            eval("return \"abcdef\".substr(2);").unwrap(),
            MacroValue::from_str("cdef")
        );
        // Negative pos counts from end.
        assert_eq!(
            eval("return \"abcdef\".substr(-3, 2);").unwrap(),
            MacroValue::from_str("de")
        );
        // substring(start, end) — different semantics.
        assert_eq!(
            eval("return \"abcdefgh\".substring(1, 4);").unwrap(),
            MacroValue::from_str("bcd")
        );
    }

    /// Block scopes must be popped on early returns. Before the fix
    /// `eval_block` used `eval_expr(expr)?` which short-circuited past
    /// `pop_scope`, leaking one scope per `return`. Mutually recursive
    /// macro helpers grew an unbounded scope stack and identifier
    /// lookups found stale outer-scope values, causing infinite loops
    /// (tink.Json.parseValue ↔ parseArray ↔ parseNumber).
    #[test]
    fn test_block_scope_popped_on_early_return() {
        // Deeply nested early returns must not leak scopes — if they
        // did, this test would hang or produce wrong results because
        // the outer `pos` would shadow each inner `pos` in turn.
        let source = r#"
            var pos = 0;
            for (i in 0...10) {
                if (i > 5) {
                    pos = 99; // late assignment
                    if (i == 7) {
                        // early-return-style nested block
                    }
                }
            }
            return pos;
        "#;
        assert_eq!(eval(source).unwrap(), MacroValue::Int(99));
    }

    /// `expr.expr` and `expr.pos` on a `MacroValue::Expr` must return AST
    /// metadata, not unwrap the wrapped value. Build/parse macros use
    /// `key.expr.expr` (with key being a parseString-returned Object) to
    /// pattern-match on `EConst(CString(_))` — the unwrap step was making
    /// `key.expr` collapse into a bare `MacroValue::String`, so `.expr`
    /// then errored with "String has no field 'expr'".
    #[test]
    fn test_field_access_preserves_expr_for_introspection() {
        // Build an Object with an Expr field (simulating
        // `{expr: macro $v{result}, ...}` from parseString)
        let mut interp = MacroInterpreter::new(MacroRegistry::new());
        let inner = parser::Expr {
            kind: parser::ExprKind::String("hello".to_string()),
            span: parser::Span::default(),
        };
        let mut obj = ObjectFields::new();
        obj.insert("expr".to_string(), MacroValue::expr(inner));
        obj.insert("endPos".to_string(), MacroValue::Int(7));
        let key_obj = MacroValue::object(obj);

        // Access `.expr` once — gets the Expr value (not unwrapped).
        let key_expr = interp
            .field_access(&key_obj, "expr", crate::tast::SourceLocation::unknown())
            .unwrap();
        assert!(
            matches!(key_expr, MacroValue::Expr(_)),
            "key.expr should preserve MacroValue::Expr, got {:?}",
            key_expr
        );

        // Access `.expr` again — gets the ExprDef enum representation.
        let kind_value = interp
            .field_access(&key_expr, "expr", crate::tast::SourceLocation::unknown())
            .unwrap();
        assert!(
            matches!(kind_value, MacroValue::Enum(_, _, _)),
            "key.expr.expr should produce a MacroValue::Enum, got {:?}",
            kind_value
        );

        // Sanity: unwrap-friendly fields still work — `.length` on an
        // Expr-wrapped string falls through to String.length.
        let len = interp
            .field_access(&key_expr, "length", crate::tast::SourceLocation::unknown())
            .unwrap();
        assert_eq!(len, MacroValue::Int(5));
    }

    #[test]
    fn containers_are_shared_by_every_alias() {
        let run = |source: &str| eval(source).unwrap();
        assert_eq!(
            run("var a = [1]; var b = a; b.push(2); return a.length;"),
            MacroValue::Int(2)
        );
        assert_eq!(
            run("var o = {x: 1}; var list = [o]; list[0].x = 5; return o.x;"),
            MacroValue::Int(5)
        );
        assert_eq!(
            run("var o = {x: 1}; var holder = {o: o}; o.x = 3; return holder.o.x;"),
            MacroValue::Int(3)
        );
        assert_eq!(
            run("var m = new Map(); var n = m; n.set(\"k\", 4); return m.get(\"k\");"),
            MacroValue::Int(4)
        );
        assert_eq!(
            run("var o = {x: 1}; Reflect.setField(o, \"x\", 7); return o.x;"),
            MacroValue::Int(7)
        );
        assert_eq!(
            run("var o = {x: 1}; var c = Reflect.copy(o); c.x = 2; return o.x;"),
            MacroValue::Int(1)
        );
        assert_eq!(
            run("var a = [1]; var c = a.copy(); c.push(2); return a.length;"),
            MacroValue::Int(1)
        );
    }

    #[test]
    fn mutating_array_methods_return_what_haxe_returns() {
        let run = |source: &str| eval(source).unwrap();
        assert_eq!(run("var a = []; return a.push(5);"), MacroValue::Int(1));
        assert_eq!(
            run("var a = [1, 2]; a.pop(); return a.length;"),
            MacroValue::Int(1)
        );
        assert_eq!(run("var a = [1, 2]; return a.shift();"), MacroValue::Int(1));
        assert_eq!(
            run("var a = [1, 2, 3]; var r = a.remove(2); return r && a.length == 2;"),
            MacroValue::Bool(true)
        );
        assert_eq!(
            run("var a = [1, 2, 3, 4]; var s = a.splice(1, 2); return s.length * 10 + a.length;"),
            MacroValue::Int(22)
        );
        assert_eq!(
            run("var a = []; a[2] = 1; return a.length;"),
            MacroValue::Int(3)
        );
        assert_eq!(
            run("var a = []; a.push(a); return a.remove(a) && a.length == 0;"),
            MacroValue::Bool(true)
        );
    }

    #[test]
    fn loops_see_pushes_made_while_iterating() {
        let source = r#"
            var a = [0];
            var seen = 0;
            for (x in a) {
                seen++;
                if (a.length < 5) a.push(x + 1);
            }
            return seen;
        "#;
        assert_eq!(eval(source).unwrap(), MacroValue::Int(5));
    }

    #[test]
    fn test_array_literal() {
        let result = eval("return [1, 2, 3];").unwrap();
        match result {
            MacroValue::Array(arr) => {
                let arr = arr.read();
                assert_eq!(arr.len(), 3);
                assert_eq!(arr[0], MacroValue::Int(1));
                assert_eq!(arr[2], MacroValue::Int(3));
            }
            _ => panic!("expected Array"),
        }
    }

    #[test]
    fn test_array_index() {
        assert_eq!(
            eval("var arr = [10, 20, 30]; return arr[1];").unwrap(),
            MacroValue::Int(20)
        );
    }

    #[test]
    fn test_object_literal() {
        let result = eval("return { x: 1, y: 2 };").unwrap();
        match result {
            MacroValue::Object(map) => {
                assert_eq!(map.read().get("x"), Some(&MacroValue::Int(1)));
                assert_eq!(map.read().get("y"), Some(&MacroValue::Int(2)));
            }
            _ => panic!("expected Object"),
        }
    }

    #[test]
    fn test_field_access() {
        assert_eq!(
            eval("var obj = { x: 42 }; return obj.x;").unwrap(),
            MacroValue::Int(42)
        );
    }

    #[test]
    fn test_trace() {
        let full_source =
            "class Test { static function main() { trace(\"hello\"); return null; } }";
        let file =
            parser::parse_haxe_file("test.hx", full_source, false).expect("parse should succeed");

        let registry = MacroRegistry::new();
        let mut interp = MacroInterpreter::new(registry);

        if let Some(parser::TypeDeclaration::Class(class)) = file.declarations.first() {
            for field in &class.fields {
                if let parser::ClassFieldKind::Function(func) = &field.kind {
                    if let Some(body) = &func.body {
                        let _ = interp.eval_expr(body);
                    }
                }
            }
        }

        assert_eq!(interp.trace_output(), &["hello"]);
    }

    #[test]
    fn test_function_literal() {
        assert_eq!(
            eval("var add = function(a, b) { return a + b; }; return add(3, 4);").unwrap(),
            MacroValue::Int(7)
        );
    }

    #[test]
    fn test_logical_operators() {
        assert_eq!(
            eval("return true && false;").unwrap(),
            MacroValue::Bool(false)
        );
        assert_eq!(
            eval("return false || true;").unwrap(),
            MacroValue::Bool(true)
        );
        assert_eq!(eval("return !true;").unwrap(), MacroValue::Bool(false));
    }

    #[test]
    fn test_break_in_while() {
        assert_eq!(
            eval("var x = 0; while (true) { x = x + 1; if (x >= 3) break; } return x;").unwrap(),
            MacroValue::Int(3)
        );
    }

    #[test]
    fn test_for_loop() {
        assert_eq!(
            eval("var sum = 0; for (x in [1, 2, 3]) { sum = sum + x; } return sum;").unwrap(),
            MacroValue::Int(6)
        );
    }

    #[test]
    fn test_ternary() {
        assert_eq!(eval("return true ? 1 : 2;").unwrap(), MacroValue::Int(1));
        assert_eq!(eval("return false ? 1 : 2;").unwrap(), MacroValue::Int(2));
    }

    #[test]
    fn test_compound_assignment() {
        assert_eq!(
            eval("var x = 10; x += 5; return x;").unwrap(),
            MacroValue::Int(15)
        );
        assert_eq!(
            eval("var x = 10; x -= 3; return x;").unwrap(),
            MacroValue::Int(7)
        );
    }

    // ===== Edge case tests (Phase 7) =====

    #[test]
    fn test_nested_if_else() {
        assert_eq!(
            eval("var x = 10; if (x > 5) { if (x > 8) { return 1; } else { return 2; } } else { return 3; }").unwrap(),
            MacroValue::Int(1)
        );
    }

    #[test]
    fn test_try_catch_recovery() {
        // Try/catch should catch runtime errors
        let source = r#"
            try {
                var x = 1 % 0;
                return x;
            } catch (e) {
                return -1;
            }
        "#;
        let result = eval(source);
        assert_eq!(result.unwrap(), MacroValue::Int(-1));
    }

    #[test]
    fn test_division_by_zero_is_infinity() {
        assert_eq!(
            eval("return 10 / 0;").unwrap(),
            MacroValue::Float(f64::INFINITY)
        );
    }

    #[test]
    fn test_modulo_by_zero_error() {
        let result = eval("return 10 % 0;");
        assert!(result.is_err());
        assert!(!result.unwrap_err().is_control_flow());
    }

    #[test]
    fn test_undefined_variable_error() {
        let result = eval("return nonexistent;");
        assert!(result.is_err());
        match result.unwrap_err() {
            MacroError::UndefinedVariable { name, .. } => {
                assert_eq!(name, "nonexistent");
            }
            other => panic!("expected UndefinedVariable, got {:?}", other),
        }
    }

    #[test]
    fn test_nested_array_access() {
        assert_eq!(
            eval("var arr = [[1, 2], [3, 4]]; return arr[1][0];").unwrap(),
            MacroValue::Int(3)
        );
    }

    #[test]
    fn test_string_comparison() {
        assert_eq!(
            eval("return \"abc\" == \"abc\";").unwrap(),
            MacroValue::Bool(true)
        );
        assert_eq!(
            eval("return \"abc\" == \"def\";").unwrap(),
            MacroValue::Bool(false)
        );
    }

    #[test]
    fn test_null_handling() {
        assert_eq!(eval("return null;").unwrap(), MacroValue::Null);
        assert_eq!(
            eval("return null == null;").unwrap(),
            MacroValue::Bool(true)
        );
    }

    #[test]
    fn array_comprehension_guards_filter_without_inserting_nulls() {
        assert_eq!(
            eval("var values = [for (i in 0...6) if (i > 0) if (i % 2 == 0) i]; return values;")
                .unwrap(),
            MacroValue::array(vec![MacroValue::Int(2), MacroValue::Int(4)])
        );
        assert_eq!(
            eval("return [for (i in 0...3) {var x = i * 2; if (x > 0) x;}];").unwrap(),
            MacroValue::array(vec![MacroValue::Int(2), MacroValue::Int(4)])
        );
        assert_eq!(
            eval("return [for (i in 0...3) if (i > 0) for (j in 0...2) i + j];").unwrap(),
            MacroValue::array(vec![
                MacroValue::Int(1),
                MacroValue::Int(2),
                MacroValue::Int(2),
                MacroValue::Int(3)
            ])
        );
        assert_eq!(
            eval("return [for (i in 0...2) if (i == 0) null else i];").unwrap(),
            MacroValue::array(vec![MacroValue::Null, MacroValue::Int(1)])
        );
    }

    #[test]
    fn test_boolean_negation() {
        assert_eq!(eval("return !true;").unwrap(), MacroValue::Bool(false));
        assert_eq!(eval("return !false;").unwrap(), MacroValue::Bool(true));
    }

    #[test]
    fn test_numeric_negation() {
        assert_eq!(eval("return -42;").unwrap(), MacroValue::Int(-42));
    }

    #[test]
    fn test_sequential_returns() {
        // Only the first return should take effect
        assert_eq!(
            eval("var x = 0; x = 1; return x;").unwrap(),
            MacroValue::Int(1)
        );
    }

    #[test]
    fn test_while_break() {
        assert_eq!(
            eval("var i = 0; while (true) { i += 1; if (i >= 5) { break; } } return i;").unwrap(),
            MacroValue::Int(5)
        );
    }

    #[test]
    fn test_while_continue() {
        assert_eq!(
            eval("var sum = 0; var i = 0; while (i < 10) { i += 1; if (i % 2 == 0) { continue; } sum += i; } return sum;").unwrap(),
            MacroValue::Int(25) // 1+3+5+7+9
        );
    }

    #[test]
    fn test_float_arithmetic() {
        assert_eq!(eval("return 3.14 * 2.0;").unwrap(), MacroValue::Float(6.28));
    }

    #[test]
    fn test_mixed_int_float_arithmetic() {
        // When mixing int and float, result should be float
        let result = eval("return 3 + 0.14;").unwrap();
        match result {
            MacroValue::Float(f) => assert!((f - 3.14).abs() < 0.001),
            other => panic!("expected Float, got {:?}", other),
        }
    }
}

/// An expression written where a pattern goes, read as that pattern.
pub(crate) fn pattern_of_expr(expr: &Expr) -> parser::Pattern {
    use parser::Pattern as P;
    match &expr.kind {
        ExprKind::Ident(n) if n == "_" => P::Underscore,
        ExprKind::Ident(n) if expr_enum_value(n).is_some() => P::Const(expr.clone()),
        ExprKind::Ident(n) => P::Var(n.clone()),
        ExprKind::Null => P::Null,
        ExprKind::Paren(inner) => pattern_of_expr(inner),
        ExprKind::Binary {
            left,
            op: BinaryOp::BitOr,
            right,
        } => P::Or(vec![pattern_of_expr(left), pattern_of_expr(right)]),
        ExprKind::Array(items) => P::Array(items.iter().map(pattern_of_expr).collect()),
        ExprKind::Call { expr: callee, args } => {
            let name = match &callee.kind {
                ExprKind::Ident(n) => Some(n.clone()),
                ExprKind::Field { field, .. } => Some(field.clone()),
                _ => None,
            };
            match name {
                Some(name) => P::Constructor {
                    path: parser::TypePath {
                        package: Vec::new(),
                        name,
                        sub: None,
                    },
                    params: args.iter().map(pattern_of_expr).collect(),
                },
                None => P::Const(expr.clone()),
            }
        }
        _ => P::Const(expr.clone()),
    }
}

/// The haxe.macro enums whose constructors take no arguments, as values:
/// `SingleQuotes`, `OpAdd`, `APublic`...
pub(crate) fn expr_enum_value(name: &str) -> Option<&'static str> {
    Some(match name {
        "DoubleQuotes" | "SingleQuotes" => "StringLiteralKind",
        "OpAdd" | "OpMult" | "OpDiv" | "OpSub" | "OpAssign" | "OpEq" | "OpNotEq" | "OpGt"
        | "OpGte" | "OpLt" | "OpLte" | "OpAnd" | "OpOr" | "OpXor" | "OpBoolAnd" | "OpBoolOr"
        | "OpShl" | "OpShr" | "OpUShr" | "OpMod" | "OpInterval" | "OpArrow" | "OpIn"
        | "OpNullCoal" => "Binop",
        "EBreak" | "EContinue" => "ExprDef",
        "FAnonymous" | "FArrow" => "FunctionKind",
        "OpIncrement" | "OpDecrement" | "OpNot" | "OpNeg" | "OpNegBits" | "OpSpread" => "Unop",
        "Unquoted" | "Quoted" => "QuoteStatus",
        "Normal" | "Safe" => "EFieldKind",
        "TDStructure" | "TDEnum" => "TypeDefKind",
        _ => return None,
    })
}

/// A value's fields as an object pattern reads them. An `Expr` presents as
/// `{expr, pos}`, the structure haxe.macro.Expr is.
impl MacroInterpreter {
    fn object_view(&self, value: &MacroValue) -> Option<Arc<ObjectFields>> {
        match value {
            MacroValue::Object(map) => Some(map.read()),
            MacroValue::Expr(e) => {
                let e = e.read();
                let mut map = ObjectFields::new();
                map.insert(
                    "expr".to_string(),
                    ast_bridge::expr_kind_to_value(&e.kind, e.span),
                );
                map.insert(
                    "pos".to_string(),
                    self.field_access(value, "pos", SourceLocation::unknown())
                        .ok()?,
                );
                Some(Arc::new(map))
            }
            _ => None,
        }
    }
}

/// The bare constructor names an initialiser yields as its value: the
/// callee of a call or an identifier, through branches and a block's last
/// expression.
fn result_constructor_sites(expr: &Expr, sites: &mut Vec<usize>) {
    match &expr.kind {
        ExprKind::Ident(_) => sites.push(expr as *const Expr as usize),
        ExprKind::Call { expr: callee, .. } if matches!(callee.kind, ExprKind::Ident(_)) => {
            sites.push(&**callee as *const Expr as usize)
        }
        ExprKind::Paren(inner) => result_constructor_sites(inner, sites),
        ExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } => {
            result_constructor_sites(then_expr, sites);
            result_constructor_sites(else_expr, sites);
        }
        ExprKind::If {
            then_branch,
            else_branch,
            ..
        } => {
            result_constructor_sites(then_branch, sites);
            if let Some(branch) = else_branch {
                result_constructor_sites(branch, sites);
            }
        }
        ExprKind::Switch { cases, default, .. } => {
            for case in cases {
                result_constructor_sites(&case.body, sites);
            }
            if let Some(branch) = default {
                result_constructor_sites(branch, sites);
            }
        }
        ExprKind::Block(elements) => {
            if let Some(parser::BlockElement::Expr(last)) = elements.last() {
                result_constructor_sites(last, sites);
            }
        }
        _ => {}
    }
}

/// The one-character string of an ASCII character, shared.
fn ascii_string(c: char) -> Arc<str> {
    static TABLE: std::sync::OnceLock<Vec<Arc<str>>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        (0u8..128)
            .map(|byte| Arc::from((byte as char).to_string().as_str()))
            .collect()
    });
    Arc::clone(&table[c as usize])
}
