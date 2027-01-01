//! TAST to HIR Lowering
//!
//! This module converts the Typed AST (TAST) to High-level IR (HIR).
//! HIR preserves most source-level constructs while adding:
//! - Resolved symbols and types
//! - Lifetime and ownership information
//! - Desugared syntax (e.g., for-in to iterators)

use tracing::{debug, warn};

use crate::ir::hir::*;
use crate::semantic_graph::SemanticGraphs;
use crate::stdlib::{MethodSignature, StdlibMapping};
use crate::tast::{
    InternedString, LifetimeId, ScopeId, SourceLocation, StringInterner, SymbolId, SymbolTable,
    TypeId, TypeKind, TypeTable, Visibility, node::*,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// An abstract's non-macro `@:op(a.b)` method, as a field read or write
/// calls it.
struct OperatorResolver {
    method: SymbolId,
    result_type: TypeId,
    /// The abstract, when the method is static and takes the receiver first.
    static_owner: Option<SymbolId>,
    /// Trailing optional parameters past the explicit arguments: type and
    /// default.
    defaults: Vec<(TypeId, Option<TypedExpression>)>,
}

/// Context for lowering TAST to HIR
pub struct TastToHirContext<'a> {
    /// Symbol table from TAST
    symbol_table: &'a SymbolTable,

    /// Type table from TAST
    type_table: &'a Rc<RefCell<TypeTable>>,

    /// String interner from TAST
    string_interner: &'a mut StringInterner,

    /// Semantic graphs for additional information
    semantic_graphs: Option<&'a SemanticGraphs>,

    /// Current module being built
    module: HirModule,

    /// Current scope
    current_scope: ScopeId,

    /// The type a switch's case patterns are matched against, while they are
    /// lowered: it says which enum a constructor name belongs to.
    pattern_subject: Option<TypeId>,

    /// Current lifetime
    current_lifetime: LifetimeId,

    /// Loop labels for break/continue
    loop_labels: Vec<Option<SymbolId>>,

    /// Error accumulator
    errors: Vec<LoweringError>,

    /// Counter for generating unique temporary variable names
    temp_var_counter: u32,
    /// The callee of the call being lowered: an enum constructor there is
    /// constructed, not taken as a function value.
    call_callee: Option<usize>,

    /// Current file being processed (for validation)
    current_file: Option<&'a TypedFile>,

    /// Imported inline abstract bodies, indexed by their declaring symbol.
    imported_abstracts: BTreeMap<SymbolId, &'a TypedAbstract>,

    /// Standard library runtime function mapping
    stdlib_mapping: &'static StdlibMapping,

    /// Inline variable values (for static inline vars that need constant evaluation)
    /// Maps symbol ID to the evaluated literal value (preserving type)
    inline_var_values: BTreeMap<SymbolId, HirLiteral>,
    /// The keys of `inline_var_values` by symbol name, in SymbolId order.
    inline_vars_by_name: BTreeMap<InternedString, std::collections::BTreeSet<SymbolId>>,

    /// Cross-file index of `@:op`-tagged methods on classes/abstracts.
    /// Key: `(class_or_abstract_symbol, operator_name)` where operator_name is
    /// "Add", "Sub", "Mul", "Div", etc. (BinaryOperator) or "Neg", "Not"
    /// (UnaryOperator) — see `op_key_for_binary` / `op_key_for_unary`.
    /// Value: the overloads in declaration order.
    /// Seeded from imported/loaded files so `a + b` on a stdlib type like
    /// `Tensor` works from user code.
    class_operator_methods: BTreeMap<(SymbolId, String), Vec<SymbolId>>,
    commutative_operator_methods: std::collections::BTreeSet<SymbolId>,
    native_abstract_operators: std::collections::BTreeSet<SymbolId>,
    /// The file, type and method whose code is lowering, for `haxe.PosInfos`.
    pos_file_name: String,
    pos_class: Option<SymbolId>,
    pos_method: Option<SymbolId>,
}

#[derive(Debug)]
pub struct LoweringError {
    pub message: String,
    pub location: SourceLocation,
}

/// Result type for lowering operations that can recover from errors
pub enum LoweringResult<T> {
    /// Successful lowering
    Ok(T),
    /// Complete failure - cannot produce any result
    Error(LoweringError),
    /// Partial success - produced a result but with errors
    Partial(T, Vec<LoweringError>),
}

impl<T> LoweringResult<T> {
    /// Convert to Result, treating partial success as success
    pub fn to_result(self) -> Result<T, Vec<LoweringError>> {
        match self {
            LoweringResult::Ok(value) => Ok(value),
            LoweringResult::Partial(value, _) => Ok(value),
            LoweringResult::Error(err) => Err(vec![err]),
        }
    }

    /// Check if this is a successful result (Ok or Partial)
    pub fn is_successful(&self) -> bool {
        !matches!(self, LoweringResult::Error(_))
    }

    /// Extract any errors from the result
    pub fn errors(&self) -> Vec<LoweringError> {
        match self {
            LoweringResult::Ok(_) => vec![],
            LoweringResult::Error(err) => vec![err.clone()],
            LoweringResult::Partial(_, errors) => errors.clone(),
        }
    }
}

impl Clone for LoweringError {
    fn clone(&self) -> Self {
        Self {
            message: self.message.clone(),
            location: self.location,
        }
    }
}

impl<'a> TastToHirContext<'a> {
    fn is_type_value_expr(&self, expr: &HirExpr) -> bool {
        let HirExprKind::Variable { symbol, .. } = &expr.kind else {
            return false;
        };
        let Some(sym) = self.symbol_table.get_symbol(*symbol) else {
            return false;
        };
        matches!(
            sym.kind,
            crate::tast::SymbolKind::Class
                | crate::tast::SymbolKind::Enum
                | crate::tast::SymbolKind::Interface
                | crate::tast::SymbolKind::Abstract
        ) || matches!(
            self.string_interner.get(sym.name),
            Some("Class" | "Enum" | "Dynamic")
        )
    }

    fn named_type_value(&self, expr: &HirExpr) -> Option<TypeId> {
        let HirExprKind::Variable { symbol, .. } = &expr.kind else {
            return None;
        };
        let sym = self.symbol_table.get_symbol(*symbol)?;
        (!matches!(self.string_interner.get(sym.name), Some("Class" | "Enum"))
            && self.is_type_value_expr(expr)
            && self.type_table.borrow().get(sym.type_id).is_some())
        .then_some(sym.type_id)
    }

    /// Create a new lowering context
    pub fn new(
        symbol_table: &'a SymbolTable,
        type_table: &'a Rc<RefCell<TypeTable>>,
        string_interner: &'a mut StringInterner,
        module_name: String,
    ) -> Self {
        Self {
            symbol_table,
            type_table,
            string_interner,
            semantic_graphs: None,
            module: HirModule {
                name: module_name,
                imports: Vec::new(),
                types: indexmap::IndexMap::new(), // Use IndexMap for deterministic ordering
                functions: indexmap::IndexMap::new(),
                globals: BTreeMap::new(),
                metadata: HirMetadata {
                    source_file: String::new(),
                    language_version: "1.0".to_string(),
                    target_platforms: vec!["js".to_string()],
                    optimization_hints: Vec::new(),
                },
            },
            current_scope: ScopeId::from_raw(0),
            pattern_subject: None,
            current_lifetime: LifetimeId::from_raw(0),
            loop_labels: Vec::new(),
            errors: Vec::new(),
            temp_var_counter: 0,
            call_callee: None,
            current_file: None,
            imported_abstracts: BTreeMap::new(),
            stdlib_mapping: StdlibMapping::builtin(),
            inline_var_values: BTreeMap::new(),
            inline_vars_by_name: BTreeMap::new(),
            class_operator_methods: BTreeMap::new(),
            commutative_operator_methods: std::collections::BTreeSet::new(),
            native_abstract_operators: std::collections::BTreeSet::new(),
            pos_file_name: String::new(),
            pos_class: None,
            pos_method: None,
        }
    }

    /// Set semantic graphs for additional analysis info
    pub fn set_semantic_graphs(&mut self, graphs: &'a SemanticGraphs) {
        self.semantic_graphs = Some(graphs);
    }

    /// Seed inline var values from imported/loaded typed files so that
    /// cross-file `static inline var` references (like TextureUsage.RENDER_ATTACHMENT)
    /// can be resolved during HIR lowering of the current file.
    pub fn seed_inline_vars_from_imports(&mut self, imported_files: &[&TypedFile]) {
        for file in imported_files {
            self.evaluate_inline_static_vars(file);
        }
    }

    /// Seed the `class_operator_methods` index from imported files plus the
    /// current file. Lets `a + b` on a class declared in stdlib (like Tensor)
    /// resolve when used from user code.
    pub fn seed_class_operator_methods(
        &mut self,
        imported_files: &[&TypedFile],
        current: Option<&TypedFile>,
    ) {
        let mut all: Vec<&TypedFile> = imported_files.to_vec();
        if let Some(c) = current {
            all.push(c);
        }
        for file in all {
            for class_def in &file.classes {
                for method in &class_def.methods {
                    if method.metadata.is_commutative {
                        self.commutative_operator_methods.insert(method.symbol_id);
                    }
                    for (op_str, _params) in &method.metadata.operator_metadata {
                        if let Some(op) = Self::parse_operator_from_metadata(op_str) {
                            let key = Self::op_key_for_binary(&op);
                            self.class_operator_methods
                                .entry((class_def.symbol_id, key))
                                .or_default()
                                .push(method.symbol_id);
                        }
                    }
                }
            }
            // Abstracts can also be cross-file (e.g. SIMD4f); index them too
            // so that abstract @:op resolves regardless of which file declared it.
            for abstract_def in &file.abstracts {
                for method in &abstract_def.methods {
                    if method.metadata.is_commutative {
                        self.commutative_operator_methods.insert(method.symbol_id);
                    }
                    for (op_str, _params) in &method.metadata.operator_metadata {
                        if let Some(op) = Self::parse_unary_operator_from_metadata(op_str)
                            .filter(|_| !method.body.is_empty())
                        {
                            self.class_operator_methods
                                .entry((abstract_def.symbol_id, format!("{op:?}")))
                                .or_default()
                                .push(method.symbol_id);
                        }
                        if let Some(op) = Self::parse_operator_from_metadata(op_str) {
                            // A bodyless extern is implemented by its `@:native` sibling.
                            let implementation = method
                                .body
                                .is_empty()
                                .then(|| self.native_implementation(abstract_def, method.name))
                                .flatten();
                            if method.body.is_empty()
                                && implementation.is_none()
                                && Self::compound_assignment_operator(&op).is_some()
                            {
                                continue;
                            }
                            if method.body.is_empty() && implementation.is_none() {
                                self.native_abstract_operators.insert(method.symbol_id);
                            }
                            let key = Self::op_key_for_binary(&op);
                            self.class_operator_methods
                                .entry((abstract_def.symbol_id, key))
                                .or_default()
                                .push(implementation.unwrap_or(method.symbol_id));
                        }
                    }
                }
            }
        }
    }

    /// Stable string key for a `BinaryOperator` variant, used to index
    /// `class_operator_methods`. Mirrors `parse_operator_from_metadata`.
    fn op_key_for_binary(op: &BinaryOperator) -> String {
        match op {
            BinaryOperator::Add => "Add",
            BinaryOperator::Ushr => "Ushr",
            BinaryOperator::Shr => "Shr",
            BinaryOperator::Shl => "Shl",
            BinaryOperator::BitXor => "BitXor",
            BinaryOperator::BitOr => "BitOr",
            BinaryOperator::BitAnd => "BitAnd",
            BinaryOperator::AndAssign => "AndAssign",
            BinaryOperator::OrAssign => "OrAssign",
            BinaryOperator::XorAssign => "XorAssign",
            BinaryOperator::ShlAssign => "ShlAssign",
            BinaryOperator::ShrAssign => "ShrAssign",
            BinaryOperator::UshrAssign => "UshrAssign",
            BinaryOperator::ModAssign => "ModAssign",
            BinaryOperator::DivAssign => "DivAssign",
            BinaryOperator::MulAssign => "MulAssign",
            BinaryOperator::SubAssign => "SubAssign",
            BinaryOperator::AddAssign => "AddAssign",
            BinaryOperator::Sub => "Sub",
            BinaryOperator::Mul => "Mul",
            BinaryOperator::Div => "Div",
            BinaryOperator::Mod => "Mod",
            BinaryOperator::Eq => "Eq",
            BinaryOperator::Ne => "Ne",
            BinaryOperator::Lt => "Lt",
            BinaryOperator::Le => "Le",
            BinaryOperator::Gt => "Gt",
            BinaryOperator::Ge => "Ge",
            BinaryOperator::In => "In",
            _ => "Other",
        }
        .to_string()
    }

    /// Seed inline var values from the global name-keyed map (populated from BLADE cache).
    /// This resolves constants like Key.ESCAPE when the defining file was loaded from cache
    /// (no TypedFile available). Looks up SymbolIds by matching class+field names.
    pub fn seed_inline_vars_from_global(
        &mut self,
        global_vars: &BTreeMap<String, crate::ir::blade::BladeInlineValue>,
    ) {
        if global_vars.is_empty() {
            return;
        }
        let symbol_table = &self.symbol_table;
        let string_interner = &self.string_interner;

        // Every (key, value) for each field name; a key is
        // "ClassName.fieldName" or "package.ClassName.fieldName".
        let mut by_field: BTreeMap<&str, Vec<(&str, HirLiteral)>> = BTreeMap::new();
        for (key, value) in global_vars {
            let dot_pos = key.rfind('.').unwrap_or(0);
            let field_name = &key[dot_pos + 1..];
            let literal = match value {
                crate::ir::blade::BladeInlineValue::Int(v) => HirLiteral::Int(*v),
                crate::ir::blade::BladeInlineValue::Float(v) => HirLiteral::Float(*v),
                crate::ir::blade::BladeInlineValue::Bool(v) => HirLiteral::Bool(*v),
                crate::ir::blade::BladeInlineValue::String(_) => continue,
            };
            by_field
                .entry(field_name)
                .or_default()
                .push((key.as_str(), literal));
        }
        if by_field.is_empty() {
            return;
        }

        // A symbol takes the value whose key names its own class: a static
        // field's qualified name is `Class.field`, the key may add a package.
        // A static without one takes a value only when its name has just one;
        // a local never does.
        let mut seeded = Vec::new();
        for (field_name, values) in &by_field {
            let Some(name) = string_interner.get_id(field_name) else {
                continue;
            };
            for sym in symbol_table.find_symbols_named(name, |sym| {
                matches!(sym.kind, crate::tast::SymbolKind::Variable)
            }) {
                let qname = sym.qualified_name.and_then(|q| string_interner.get(q));
                let literal = match qname {
                    Some(q) => values
                        .iter()
                        .find(|(key, _)| {
                            *key == q
                                || key
                                    .strip_suffix(q)
                                    .is_some_and(|package| package.ends_with('.'))
                        })
                        .map(|(_, literal)| literal),
                    None if values.len() == 1 && sym.is_static() => Some(&values[0].1),
                    None => None,
                };
                if let Some(literal) = literal {
                    seeded.push((sym.id, literal.clone()));
                }
            }
        }
        for (sym_id, literal) in seeded {
            if !self.inline_var_values.contains_key(&sym_id) {
                self.insert_inline_value(sym_id, literal);
            }
        }
    }

    fn insert_inline_value(&mut self, symbol: SymbolId, literal: HirLiteral) {
        if let Some(sym) = self.symbol_table.get_symbol(symbol) {
            self.inline_vars_by_name
                .entry(sym.name)
                .or_default()
                .insert(symbol);
        }
        self.inline_var_values.insert(symbol, literal);
    }

    /// The first inline value, in SymbolId order, held by a symbol named
    /// `name` and accepted by `accept`.
    fn inline_value_named(
        &self,
        name: InternedString,
        accept: impl Fn(&crate::tast::Symbol) -> bool,
    ) -> Option<HirLiteral> {
        self.inline_vars_by_name
            .get(&name)?
            .iter()
            .find(|id| self.symbol_table.get_symbol(**id).is_some_and(&accept))
            .and_then(|id| self.inline_var_values.get(id).cloned())
    }

    /// Helper methods to get builtin types from type table
    fn get_void_type(&self) -> TypeId {
        self.type_table.borrow().void_type()
    }

    /// The scalar a `Null<scalar>` wraps; any other type as it is.
    fn optional_scalar_inner(&self, ty: TypeId) -> TypeId {
        let table = self.type_table.borrow();
        match table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type })
                if matches!(
                    table.get(*inner_type).map(|t| &t.kind),
                    Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool)
                ) =>
            {
                *inner_type
            }
            _ => ty,
        }
    }

    fn get_bool_type(&self) -> TypeId {
        self.type_table.borrow().bool_type()
    }

    fn get_int_type(&self) -> TypeId {
        self.type_table.borrow().int_type()
    }

    fn get_string_type(&self) -> TypeId {
        self.type_table.borrow().string_type()
    }

    fn get_null_type(&self) -> TypeId {
        // Use dynamic type for null for now
        self.type_table.borrow().dynamic_type()
    }

    fn get_dynamic_type(&self) -> TypeId {
        self.type_table.borrow().dynamic_type()
    }

    /// Pre-process static variables to evaluate their constant values
    /// This handles cases like: static inline var SOLAR_MASS = 4.0 * PI * PI;
    /// where PI is also a static inline var
    fn evaluate_inline_static_vars(&mut self, file: &TypedFile) {
        // Collect all static fields that need evaluation (from classes and abstracts)
        // Only inline fields marked `inline` or `final`. Mutable (var) static fields
        // without `inline` must NOT be inlined — they can be mutated at runtime.
        let symbol_table = &self.symbol_table;
        let is_inline_field = |field: &&crate::tast::node::TypedField| -> bool {
            // Check symbol flags for INLINE
            if let Some(sym) = symbol_table.get_symbol(field.symbol_id) {
                if sym.is_inline() {
                    return true;
                }
            }
            // Also inline final (immutable) fields
            field.mutability != crate::tast::symbols::Mutability::Mutable
        };
        let static_fields: Vec<_> = file
            .classes
            .iter()
            .flat_map(|class| class.fields.iter())
            .filter(|field| {
                field.is_static && field.initializer.is_some() && is_inline_field(field)
            })
            .chain(
                file.abstracts
                    .iter()
                    .flat_map(|abs| {
                        // An enum abstract's values are of the abstract's type;
                        // its other statics are ordinary fields.
                        let type_table = &self.type_table;
                        abs.fields.iter().filter(move |field| {
                            let own = matches!(
                                type_table.borrow().get(field.field_type).map(|t| &t.kind),
                                Some(TypeKind::Abstract { symbol_id, .. }) if *symbol_id == abs.symbol_id
                            );
                            (abs.is_enum_abstract && own) || is_inline_field(field)
                        })
                    })
                    .filter(|field| field.is_static && field.initializer.is_some()),
            )
            .map(|field| (field.symbol_id, field.initializer.as_ref().unwrap().clone()))
            .collect();

        // Keep evaluating until no new values are discovered (fixpoint)
        loop {
            let prev_count = self.inline_var_values.len();

            for (symbol_id, init_expr) in &static_fields {
                if !self.inline_var_values.contains_key(symbol_id) {
                    if let Some(literal) = self.try_evaluate_const_expr(init_expr) {
                        self.insert_inline_value(*symbol_id, literal);
                    }
                }
            }

            // Stop when no new values were discovered
            if self.inline_var_values.len() == prev_count {
                break;
            }
        }
    }

    /// Try to evaluate a constant expression to a literal value
    /// Returns Some(HirLiteral) if the expression can be fully evaluated at compile time
    /// Preserves the type (Int vs Float) of the original expression
    fn try_evaluate_const_expr(&self, expr: &TypedExpression) -> Option<HirLiteral> {
        use crate::tast::node::{BinaryOperator, UnaryOperator};

        match &expr.kind {
            TypedExpressionKind::Literal { value } => {
                // Only handle numeric literals for constant evaluation
                match value {
                    LiteralValue::Int(i) => Some(HirLiteral::Int(*i)),
                    LiteralValue::Float(f) => Some(HirLiteral::Float(*f)),
                    LiteralValue::Bool(b) => Some(HirLiteral::Bool(*b)),
                    LiteralValue::String(s) => Some(HirLiteral::String(self.intern_str(s))),
                    _ => None, // Regex and other literals not supported in const eval
                }
            }
            TypedExpressionKind::Variable { symbol_id, .. } => {
                // Check if this is an already-evaluated inline variable
                self.inline_var_values.get(symbol_id).cloned()
            }
            TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => {
                // Qualified enum-abstract constants (`Enum1.AA`) participate
                // in the same constant-expression fixpoint as bare constants.
                self.inline_var_values.get(field_symbol).cloned()
            }
            TypedExpressionKind::BinaryOp {
                operator,
                left,
                right,
            } => {
                let lhs = self.try_evaluate_const_expr(left)?;
                let rhs = self.try_evaluate_const_expr(right)?;

                // Evaluate based on types - prefer float if either operand is float
                match (&lhs, &rhs) {
                    (HirLiteral::Float(l), HirLiteral::Float(r)) => match operator {
                        BinaryOperator::Add => Some(HirLiteral::Float(l + r)),
                        BinaryOperator::Sub => Some(HirLiteral::Float(l - r)),
                        BinaryOperator::Mul => Some(HirLiteral::Float(l * r)),
                        BinaryOperator::Div => Some(HirLiteral::Float(l / r)),
                        _ => None,
                    },
                    (HirLiteral::Float(l), HirLiteral::Int(r)) => {
                        let r = *r as f64;
                        match operator {
                            BinaryOperator::Add => Some(HirLiteral::Float(l + r)),
                            BinaryOperator::Sub => Some(HirLiteral::Float(l - r)),
                            BinaryOperator::Mul => Some(HirLiteral::Float(l * r)),
                            BinaryOperator::Div => Some(HirLiteral::Float(l / r)),
                            _ => None,
                        }
                    }
                    (HirLiteral::Int(l), HirLiteral::Float(r)) => {
                        let l = *l as f64;
                        match operator {
                            BinaryOperator::Add => Some(HirLiteral::Float(l + r)),
                            BinaryOperator::Sub => Some(HirLiteral::Float(l - r)),
                            BinaryOperator::Mul => Some(HirLiteral::Float(l * r)),
                            BinaryOperator::Div => Some(HirLiteral::Float(l / r)),
                            _ => None,
                        }
                    }
                    (HirLiteral::Int(l), HirLiteral::Int(r)) => match operator {
                        BinaryOperator::Add => Some(HirLiteral::Int(l + r)),
                        BinaryOperator::Sub => Some(HirLiteral::Int(l - r)),
                        BinaryOperator::Mul => Some(HirLiteral::Int(l * r)),
                        BinaryOperator::Div => Some(HirLiteral::Int(l / r)),
                        BinaryOperator::Mod => Some(HirLiteral::Int(l % r)),
                        // Bitwise operations
                        BinaryOperator::Shl => Some(HirLiteral::Int(l << r)),
                        BinaryOperator::Shr => Some(HirLiteral::Int(l >> r)),
                        BinaryOperator::Ushr => {
                            Some(HirLiteral::Int(((*l as u32) >> (r & 31)) as i32 as i64))
                        }
                        BinaryOperator::BitAnd => Some(HirLiteral::Int(l & r)),
                        BinaryOperator::BitOr => Some(HirLiteral::Int(l | r)),
                        BinaryOperator::BitXor => Some(HirLiteral::Int(l ^ r)),
                        _ => None,
                    },
                    _ => None,
                }
            }
            TypedExpressionKind::UnaryOp { operator, operand } => {
                let val = self.try_evaluate_const_expr(operand)?;
                match operator {
                    UnaryOperator::Neg => match val {
                        HirLiteral::Float(f) => Some(HirLiteral::Float(-f)),
                        HirLiteral::Int(i) => Some(HirLiteral::Int(-i)),
                        _ => None,
                    },
                    UnaryOperator::BitNot => match val {
                        HirLiteral::Int(i) => Some(HirLiteral::Int(!i)),
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Check if class is final
    fn is_class_final(&self, class_symbol: SymbolId) -> bool {
        if let Some(hierarchy) = self.symbol_table.get_class_hierarchy(class_symbol) {
            hierarchy.is_final
        } else {
            false
        }
    }

    /// Check if class is abstract
    fn is_class_abstract(&self, class_symbol: SymbolId) -> bool {
        if let Some(hierarchy) = self.symbol_table.get_class_hierarchy(class_symbol) {
            hierarchy.is_abstract
        } else {
            false
        }
    }

    /// Lookup enum type from a constructor symbol
    fn lookup_enum_type_from_constructor(&self, constructor: SymbolId) -> TypeId {
        // Look up constructor symbol to find its parent enum type
        if let Some(symbol_info) = self.symbol_table.get_symbol(constructor) {
            // If this is an enum variant, its type should be the enum itself
            if symbol_info.type_id != TypeId::invalid() {
                return symbol_info.type_id;
            }
            // Try to find the parent enum through the symbol's scope
            // This would require more context about the symbol hierarchy
            // For now, return the symbol's type if available
        }
        // Fallback to dynamic type
        self.get_dynamic_type()
    }

    /// Lower a typed file to HIR module
    pub fn lower_file(&mut self, file: &'a TypedFile) -> Result<HirModule, Vec<LoweringError>> {
        // Set current file for validation
        self.current_file = Some(file);
        self.pos_file_name =
            crate::tast::type_resolution::pos_infos_file_name(&file.metadata.file_path);

        // Lower imports
        for import in &file.imports {
            self.lower_import(import);
        }

        // Pre-process: Evaluate inline static variables
        // This must happen before lowering classes so that references to inline vars
        // (like SOLAR_MASS = 4.0 * PI * PI) can be resolved
        self.evaluate_inline_static_vars(file);

        // Lower type declarations (classes, interfaces, enums, etc.)
        for class in &file.classes {
            self.lower_class(class);
        }

        for interface in &file.interfaces {
            self.lower_interface(interface);
        }

        for enum_decl in &file.enums {
            self.lower_enum(enum_decl);
        }

        // Lower abstract types
        for abstract_decl in &file.abstracts {
            self.lower_abstract(abstract_decl);
        }

        // Lower type aliases
        for alias in &file.type_aliases {
            self.lower_type_alias(alias);
        }

        // Lower module-level functions
        self.pos_class = None;
        for function in &file.functions {
            let hir_func = self.lower_function(function);
            self.module.functions.insert(function.symbol_id, hir_func);
        }

        // Lower module fields (global variables)
        for field in &file.module_fields {
            self.lower_module_field(field);
        }

        if self.errors.is_empty() {
            Ok(self.module.clone())
        } else {
            Err(std::mem::take(&mut self.errors))
        }
    }

    /// The parameter types and `?` flags of the constructor a class inherits:
    /// its nearest ancestor's that declares one.
    fn inherited_constructor_params(&self, class: &TypedClass) -> Vec<(TypeId, bool)> {
        let type_table = self.type_table.borrow();
        let class_of = |ty: TypeId| match type_table.get(ty).map(|t| &t.kind) {
            Some(crate::tast::core::TypeKind::Class { symbol_id, .. }) => Some(*symbol_id),
            _ => None,
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut current = class.super_class.and_then(class_of);
        while let Some(ancestor) = current {
            if !seen.insert(ancestor) {
                break;
            }
            if let Some(ctor) = self.symbol_table.get_class_constructor(ancestor) {
                let Some(ctor_type) = self.symbol_table.get_symbol(ctor).map(|s| s.type_id) else {
                    break;
                };
                return match type_table.get(ctor_type).map(|t| &t.kind) {
                    Some(crate::tast::core::TypeKind::Function { params, labels, .. }) => params
                        .iter()
                        .enumerate()
                        .map(|(i, ty)| (*ty, labels.get(i).is_some_and(|l| l.optional)))
                        .collect(),
                    _ => Vec::new(),
                };
            }
            current = self
                .symbol_table
                .get_class_hierarchy(ancestor)
                .and_then(|h| h.superclass)
                .and_then(class_of);
        }
        Vec::new()
    }

    /// Lower a class declaration
    fn lower_class(&mut self, class: &TypedClass) {
        self.pos_class = Some(class.symbol_id);
        let mut hir_fields = Vec::new();
        let mut hir_methods = Vec::new();
        let mut hir_constructor = None;

        // Process constructors (take only the first). We pass the class
        // fields in so the constructor can run any declaration-site
        // defaults (`var x:T = expr;`) at the top of its body — without
        // this, those defaults would silently never execute.
        if let Some(constructor) = class.constructors.first() {
            let mut ctor = self.lower_constructor(constructor, &class.fields);
            // A constructor with no `super()` has a parent without one of its
            // own (Haxe requires the call otherwise); the parent's
            // declaration-site defaults still run, through its synthesised
            // constructor.
            if ctor.super_call.is_none() && class.super_class.is_some() {
                ctor.super_call = Some(HirSuperCall { args: Vec::new() });
            }
            hir_constructor = Some(ctor);
        } else if class
            .fields
            .iter()
            .any(|f| !f.is_static && f.initializer.is_some())
        {
            // A class that declares none of its own still has to run its
            // declaration-site defaults, and the branch above only reaches
            // them through a constructor that exists. A subclass is where
            // this bites: `class D extends P { var n = 2; }` inherits P's
            // constructor, which knows nothing of D's fields, so n stays 0
            // and an initialised array stays null -- a wrong value first,
            // and a null dereference wherever it is used.
            let field_inits: Vec<HirFieldInit> = class
                .fields
                .iter()
                .filter(|f| !f.is_static && f.initializer.is_some())
                .map(|f| HirFieldInit {
                    field: f.symbol_id,
                    value: self.lower_expression(f.initializer.as_ref().unwrap()),
                })
                .collect();
            // A synthesised constructor replaces the inherited one, so it takes
            // the inherited parameters and hands them to `super`, as Haxe does.
            let mut params = Vec::new();
            let mut args = Vec::new();
            for (ty, is_optional) in self.inherited_constructor_params(class) {
                let (name, symbol_id) = self.gen_temp_var();
                params.push(HirParam {
                    symbol_id,
                    name,
                    ty,
                    default: None,
                    is_optional,
                    is_rest: false,
                    ownership: Default::default(),
                });
                args.push(HirExpr::new(
                    HirExprKind::Variable {
                        symbol: symbol_id,
                        capture_mode: None,
                    },
                    ty,
                    self.current_lifetime,
                    SourceLocation::unknown(),
                ));
            }
            let super_call = class.super_class.map(|_| HirSuperCall { args });
            hir_constructor = Some(HirConstructor {
                params,
                super_call,
                field_inits,
                pre_super_stmts: Vec::new(),
                body: HirBlock {
                    statements: Vec::new(),
                    expr: None,
                    scope: self.current_scope,
                },
            });
        }

        // Process methods
        for method in &class.methods {
            hir_methods.push(HirMethod {
                function: self.lower_function(method),
                visibility: self.convert_visibility(method.visibility),
                is_static: method.is_static,
                is_override: method.metadata.is_override,
                // `abstract function foo():T;` declares the slot and leaves the
                // body to a subclass. Compiling it as an ordinary method builds
                // a function whose declared return type no value ever satisfies,
                // which installs a trap stub that SIGILLs when the override is
                // called through it.
                is_abstract: method.body.is_empty(),
            });
        }

        // Process fields
        for field in &class.fields {
            hir_fields.push(HirClassField {
                symbol_id: field.symbol_id, // Preserve symbol_id for field access lowering
                name: field.name.clone(),
                ty: field.field_type,
                init: field.initializer.as_ref().map(|e| self.lower_expression(e)),
                visibility: self.convert_visibility(field.visibility),
                is_static: field.is_static,
                is_final: !matches!(field.mutability, crate::tast::Mutability::Mutable),
                property_access: field.property_access.clone(), // Preserve property accessor info
                metadata_default: field
                    .metadata_default
                    .as_ref()
                    .map(|e| self.lower_expression(e)),
            });
        }

        // Create type ID from symbol ID (simplified)
        let type_id = TypeId::from_raw(class.symbol_id.as_raw());

        // Canonicalise the super-class type id to the same
        // symbol-derived namespace we use for `type_id` above. TAST
        // gives `class.super_class` whatever `TypeId` happened to be
        // assigned during type-checking — often a different
        // namespace from `TypeId::from_raw(symbol_id)`, which
        // breaks `Type.getSuperClass` -> `Type.getClassName` (the
        // runtime registry is keyed on the symbol-derived id, so
        // the un-canonicalised super id is a lookup miss).
        // Resolve the parent SYMBOL once, here, where the type_table lookup is
        // unambiguous. `extends` below stays a TypeId for consumers that index
        // HIR types by it, but the parent identity travels as a SymbolId so no
        // downstream pass has to recover it by reinterpreting raw bits.
        let extends_symbol = class.super_class.and_then(|super_ty| {
            let type_table = self.type_table.borrow();
            type_table.get(super_ty).and_then(|ti| match &ti.kind {
                crate::tast::core::TypeKind::Class { symbol_id, .. } => Some(*symbol_id),
                _ => None,
            })
        });
        let extends_canonical = extends_symbol.map(|sym| TypeId::from_raw(sym.as_raw()));

        // Forward selected TAST memory annotations as HIR metadata attributes
        // so downstream passes (notably MIR lowering for `@:move` strict-move
        // tracking) can detect them via the HirAttribute list. `lower_metadata`
        // remains a TODO; this is the minimal bridge for ownership semantics.
        let mut class_metadata: Vec<HirAttribute> = Vec::new();
        use crate::tast::node::MemoryAnnotation;
        for ann in &class.memory_annotations {
            // Exhaustive on purpose — no `_` arm. `manualDrop` was parsed here and
            // read by MIR (`manual_drop_classes`) but never forwarded, so every
            // annotated class silently stayed on the auto-drop path and the
            // compiler freed what the user had been told to free. A wildcard is
            // what let that sit; listing every variant makes a new annotation a
            // compile error until someone decides what it means.
            let name_str = match ann {
                MemoryAnnotation::Move => Some("move"),
                MemoryAnnotation::Managed => Some("managed"),
                MemoryAnnotation::Shared => Some("shared"),
                MemoryAnnotation::ManualDrop => Some("manualDrop"),
                // Read from the METHOD it sits on (HirFunction::is_consume),
                // not from the class, so it carries nothing here.
                MemoryAnnotation::Consume => None,
                // Parsed today, consumed by nothing downstream.
                MemoryAnnotation::SafetyWithMode(_)
                | MemoryAnnotation::Unique
                | MemoryAnnotation::Borrow
                | MemoryAnnotation::Owned
                | MemoryAnnotation::Linear
                | MemoryAnnotation::Affine
                | MemoryAnnotation::Box
                | MemoryAnnotation::Arc
                | MemoryAnnotation::Atomic
                | MemoryAnnotation::Rc => None,
            };
            if let Some(n) = name_str {
                class_metadata.push(HirAttribute {
                    name: self.string_interner.intern(n),
                    args: Vec::new(),
                });
            }
        }

        let hir_class = HirClass {
            symbol_id: class.symbol_id,
            name: class.name.clone(),
            visibility: class.visibility,
            type_params: self.lower_type_params(&class.type_parameters),
            extends: extends_canonical.or(class.super_class),
            extends_symbol,
            implements: class.interfaces.clone(),
            fields: hir_fields,
            methods: hir_methods,
            constructor: hir_constructor,
            metadata: class_metadata,
            // Look up class hierarchy info from SymbolTable
            is_final: self.is_class_final(class.symbol_id),
            is_abstract: self.is_class_abstract(class.symbol_id),
            is_extern: self
                .symbol_table
                .get_symbol(class.symbol_id)
                .map(|s| {
                    s.flags.contains(crate::tast::symbols::SymbolFlags::EXTERN)
                        || s.flags.is_native()
                })
                .unwrap_or(false),
            derived_traits: class.derived_traits.clone(),
            debug_format: class.debug_format.clone(),
        };

        self.module
            .types
            .insert(type_id, HirTypeDecl::Class(hir_class));
    }

    /// Lower an interface declaration
    fn lower_interface(&mut self, interface: &TypedInterface) {
        // Extract interface methods from method signatures
        let hir_methods: Vec<HirInterfaceMethod> = interface
            .methods
            .iter()
            .map(|method| {
                HirInterfaceMethod {
                    name: method.name.clone(),
                    type_params: Vec::new(), // Type params are on the method signature in TAST
                    params: method
                        .parameters
                        .iter()
                        .map(|p| self.lower_param(p))
                        .collect(),
                    return_type: method.return_type,
                }
            })
            .collect();

        let hir_fields = interface
            .fields
            .iter()
            .map(|field| HirInterfaceField {
                symbol_id: field.symbol_id,
                name: field.name,
                ty: field.field_type,
                property_access: field.property_access.clone(),
            })
            .collect();

        // Create type ID from symbol ID (simplified)
        let type_id = TypeId::from_raw(interface.symbol_id.as_raw());

        let hir_interface = HirInterface {
            symbol_id: interface.symbol_id,
            name: interface.name.clone(),
            type_params: self.lower_type_params(&interface.type_parameters),
            extends: interface.extends.clone(),
            fields: hir_fields,
            methods: hir_methods,
            metadata: Vec::new(), // Interfaces can have metadata
        };

        self.module
            .types
            .insert(type_id, HirTypeDecl::Interface(hir_interface));
    }

    /// Lower an enum declaration
    fn lower_enum(&mut self, enum_decl: &TypedEnum) {
        let mut hir_variants = Vec::new();

        for (i, variant) in enum_decl.variants.iter().enumerate() {
            // Extract variant fields from parameters
            // In Haxe, enum variants can have parameters like: Value(x: Int, y: String)
            let hir_fields: Vec<HirEnumField> = variant
                .parameters
                .iter()
                .map(|param| HirEnumField {
                    name: param.name.clone(),
                    ty: param.param_type,
                })
                .collect();

            hir_variants.push(HirEnumVariant {
                name: variant.name.clone(),
                native_name: variant.native_name,
                fields: hir_fields,
                discriminant: Some(i as i32),
            });
        }

        // Create type ID from symbol ID (simplified)
        let type_id = TypeId::from_raw(enum_decl.symbol_id.as_raw());

        let hir_enum = HirEnum {
            symbol_id: enum_decl.symbol_id,
            name: enum_decl.name.clone(),
            type_params: self.lower_type_params(&enum_decl.type_parameters),
            variants: hir_variants,
            metadata: Vec::new(),
        };

        self.module
            .types
            .insert(type_id, HirTypeDecl::Enum(hir_enum));
    }

    /// Lower an abstract type
    fn lower_abstract(&mut self, abstract_decl: &TypedAbstract) {
        self.pos_class = Some(abstract_decl.symbol_id);
        // Create type ID from symbol ID (simplified)
        let type_id = TypeId::from_raw(abstract_decl.symbol_id.as_raw());

        // Extract implicit conversion rules
        // @:from rules allow implicit conversion FROM other types TO this abstract
        let mut from_rules: Vec<HirCastRule> = abstract_decl
            .from_types
            .iter()
            .map(|&from_ty| {
                HirCastRule {
                    from_type: from_ty,
                    to_type: type_id,
                    is_implicit: true,
                    cast_function: None, // Keyword from — no function needed
                }
            })
            .collect();

        // @:to rules allow implicit conversion FROM this abstract TO other types
        let mut to_rules: Vec<HirCastRule> = abstract_decl
            .to_types
            .iter()
            .map(|&to_ty| {
                HirCastRule {
                    from_type: type_id,
                    to_type: to_ty,
                    is_implicit: true,
                    cast_function: None, // Keyword to — no function needed
                }
            })
            .collect();

        // Scan methods for @:from/@:to metadata and associate conversion functions
        for method in &abstract_decl.methods {
            if method.metadata.is_from_conversion
                && method.is_static
                && !method.parameters.is_empty()
            {
                // @:from static function: first param type is the source type
                let param_type = method.parameters[0].param_type;
                // Check if there's already a keyword rule for this source type
                let existing = from_rules.iter_mut().find(|r| r.from_type == param_type);
                if let Some(rule) = existing {
                    rule.cast_function = Some(method.symbol_id);
                } else {
                    // @:from method defines a new conversion rule (no keyword clause needed)
                    from_rules.push(HirCastRule {
                        from_type: param_type,
                        to_type: type_id,
                        is_implicit: true,
                        cast_function: Some(method.symbol_id),
                    });
                }
            }
            // A static `@:to` takes the underlying value; its parameter says
            // which instantiations it converts.
            if method.metadata.is_to_conversion && method.is_static && method.parameters.len() == 1
            {
                to_rules.push(HirCastRule {
                    from_type: method.parameters[0].param_type,
                    to_type: method.return_type,
                    is_implicit: true,
                    cast_function: Some(method.symbol_id),
                });
            }
            if method.metadata.is_to_conversion && !method.is_static {
                // @:to instance function: return type is the target type
                let target_type = method.return_type;
                let existing = to_rules.iter_mut().find(|r| r.to_type == target_type);
                if let Some(rule) = existing {
                    rule.cast_function = Some(method.symbol_id);
                } else {
                    to_rules.push(HirCastRule {
                        from_type: type_id,
                        to_type: target_type,
                        is_implicit: true,
                        cast_function: Some(method.symbol_id),
                    });
                }
            }
        }

        // Extract operator overloads from methods
        // Methods with @:op metadata become operators
        let operators: Vec<HirOperatorOverload> = abstract_decl
            .methods
            .iter()
            .filter_map(|_method| {
                // Check if method has @:op metadata
                // For now, return None as operators are extracted via metadata
                // which we'll handle when macro infrastructure is ready
                None
            })
            .collect();

        // Extract abstract fields
        let fields: Vec<HirClassField> = abstract_decl
            .fields
            .iter()
            .map(|field| HirClassField {
                symbol_id: field.symbol_id,
                name: field.name.clone(),
                ty: field.field_type,
                init: field.initializer.as_ref().map(|e| self.lower_expression(e)),
                visibility: self.convert_visibility(field.visibility),
                is_static: field.is_static,
                is_final: !matches!(field.mutability, crate::tast::Mutability::Mutable),
                property_access: field.property_access.clone(),
                metadata_default: field
                    .metadata_default
                    .as_ref()
                    .map(|e| self.lower_expression(e)),
            })
            .collect();

        // Lower methods (same pattern as classes)
        let hir_methods: Vec<HirMethod> = abstract_decl
            .methods
            .iter()
            .map(|method| HirMethod {
                function: self.lower_function(method),
                visibility: self.convert_visibility(method.visibility),
                is_static: method.is_static,
                is_override: false,
                is_abstract: false,
            })
            .collect();

        // A constructor computes the underlying value. It is lowered as a
        // method: `this` is the receiver slot, which the body assigns and the
        // appended return hands back. `new A(x)` calls it with a zero receiver
        // when the body is more than a single `this = e`.
        let underlying = abstract_decl
            .underlying_type
            .unwrap_or_else(|| self.get_dynamic_type());
        let mut hir_methods = hir_methods;
        for ctor in &abstract_decl.constructors {
            let mut function = self.lower_function(ctor);
            function.return_type = underlying;
            if let Some(body) = &mut function.body {
                if let Some(trailing) = body.expr.take() {
                    body.statements.push(HirStatement::Expr(*trailing));
                }
                body.statements.push(HirStatement::Return(Some(HirExpr::new(
                    HirExprKind::This,
                    underlying,
                    crate::tast::LifetimeId::invalid(),
                    ctor.source_location,
                ))));
            }
            hir_methods.push(HirMethod {
                function,
                visibility: self.convert_visibility(ctor.visibility),
                is_static: false,
                is_override: false,
                is_abstract: false,
            });
        }
        let hir_constructor = None;

        let hir_abstract = HirAbstract {
            symbol_id: abstract_decl.symbol_id,
            name: abstract_decl.name.clone(),
            type_params: self.lower_type_params(&abstract_decl.type_parameters),
            underlying: abstract_decl
                .underlying_type
                .unwrap_or_else(|| self.get_dynamic_type()),
            from_rules,
            to_rules,
            operators,
            fields,
            methods: hir_methods,
            constructor: hir_constructor,
            metadata: Vec::new(),
            forward_fields: abstract_decl.forward_fields.clone(),
        };

        self.module
            .types
            .insert(type_id, HirTypeDecl::Abstract(hir_abstract));
    }

    /// Lower a type alias
    fn lower_type_alias(&mut self, alias: &TypedTypeAlias) {
        // Create type ID from symbol ID (simplified)
        let type_id = TypeId::from_raw(alias.symbol_id.as_raw());

        let hir_alias = HirTypeAlias {
            symbol_id: alias.symbol_id,
            name: alias.name.clone(),
            type_params: self.lower_type_params(&alias.type_parameters),
            aliased_type: alias.target_type,
        };

        self.module
            .types
            .insert(type_id, HirTypeDecl::TypeAlias(hir_alias));
    }

    /// Lower a function
    fn lower_function(&mut self, function: &TypedFunction) -> HirFunction {
        let outer_method = self.pos_method.replace(function.symbol_id);
        let hir_body = if !function.body.is_empty() {
            let mut statements = self.param_default_guards(&function.parameters);
            let mut body = self.lower_block(&function.body);
            statements.append(&mut body.statements);
            body.statements = statements;
            Some(body)
        } else {
            None
        };
        self.pos_method = outer_method;

        // Check if this is the main function
        let main_name = self.string_interner.intern("main");
        let is_main = function.name == main_name;

        // Extract optimization hints from SemanticGraphs/DFG if available
        let mut metadata = self.extract_function_metadata(&function.metadata);
        if let Some(semantic_graphs) = self.semantic_graphs {
            metadata.extend(self.extract_ssa_optimization_hints(function, semantic_graphs));
        }

        // Get qualified name from symbol table
        let symbol_info = self
            .symbol_table
            .get_symbol(function.symbol_id)
            .map(|sym| (sym.qualified_name, sym.flags.is_keep()));
        let (qualified_name, is_keep) = symbol_info.unwrap_or((None, false));

        HirFunction {
            symbol_id: function.symbol_id,
            name: function.name.clone(),
            qualified_name,
            type_params: self.lower_type_params(&function.type_parameters),
            params: function
                .parameters
                .iter()
                .map(|p| self.lower_param(p))
                .collect(),
            return_type: function.return_type,
            body: hir_body,
            metadata,
            is_inline: function.effects.is_inline,
            is_macro: false,  // TODO: Extract from function metadata
            is_extern: false, // TODO: Extract from function metadata
            calling_convention: HirCallingConvention::Haxe,
            is_main,
            is_keep,
            is_consume: function
                .metadata
                .memory_annotations
                .contains(&crate::tast::MemoryAnnotation::Consume),
            source_location: function.source_location,
            is_async: matches!(
                function.effects.async_kind,
                crate::tast::node::AsyncKind::Async
            ),
        }
    }

    /// Extract optimization hints from SSA analysis in SemanticGraphs
    /// This queries the DFG without rebuilding SSA - following the architectural principle
    fn extract_ssa_optimization_hints(
        &self,
        function: &TypedFunction,
        semantic_graphs: &SemanticGraphs,
    ) -> Vec<HirAttribute> {
        let mut hints = Vec::new();

        // Query DFG for this specific function using its symbol_id
        if let Some(dfg) = semantic_graphs.data_flow.get(&function.symbol_id) {
            // Check if function is in valid SSA form
            if dfg.is_valid_ssa() {
                // Extract optimization hints from SSA analysis

                // 1. Variable usage patterns from SSA
                let total_ssa_vars = dfg.ssa_variables.len();
                if total_ssa_vars < 10 {
                    let hint_name = self.string_interner.intern("optimization_hint");
                    let hint_value = self.string_interner.intern("few_locals");
                    hints.push(HirAttribute {
                        name: hint_name,
                        args: vec![HirAttributeArg::Literal(HirLiteral::String(hint_value))],
                    });
                }

                // 2. Dead code detection from SSA
                let dead_nodes: usize = dfg
                    .nodes
                    .values()
                    .filter(|n| n.uses.is_empty() && !n.metadata.has_side_effects)
                    .count();
                if dead_nodes > 0 {
                    let dead_code_name = self.string_interner.intern("dead_code_count");
                    hints.push(HirAttribute {
                        name: dead_code_name,
                        args: vec![HirAttributeArg::Literal(HirLiteral::Int(dead_nodes as i64))],
                    });
                }

                // 3. Phi node complexity (indicates control flow complexity)
                let phi_count = dfg.metadata.phi_node_count;
                if phi_count == 0 {
                    let hint_name = self.string_interner.intern("optimization_hint");
                    let hint_value = self.string_interner.intern("straight_line_code");
                    hints.push(HirAttribute {
                        name: hint_name,
                        args: vec![HirAttributeArg::Literal(HirLiteral::String(hint_value))],
                    });
                } else if phi_count > 20 {
                    let hint_name = self.string_interner.intern("optimization_hint");
                    let hint_value = self.string_interner.intern("complex_control_flow");
                    hints.push(HirAttribute {
                        name: hint_name,
                        args: vec![HirAttributeArg::Literal(HirLiteral::String(hint_value))],
                    });
                }

                // 4. Value numbering opportunities
                if dfg.value_numbering.expr_to_value.len() > 5 {
                    let hint_name = self.string_interner.intern("optimization_hint");
                    let hint_value = self.string_interner.intern("common_subexpressions");
                    hints.push(HirAttribute {
                        name: hint_name,
                        args: vec![HirAttributeArg::Literal(HirLiteral::String(hint_value))],
                    });
                }

                // 5. Inlining hints based on function size and SSA complexity
                let node_count = dfg.nodes.len();
                if node_count < 10 && phi_count < 3 {
                    let inline_name = self.string_interner.intern("inline_candidate");
                    hints.push(HirAttribute {
                        name: inline_name,
                        args: vec![HirAttributeArg::Literal(HirLiteral::Bool(true))],
                    });
                }
            }
        }

        // Query CFG for control flow patterns
        if let Some(cfg) = semantic_graphs.control_flow.get(&function.symbol_id) {
            let block_count = cfg.blocks.len();
            if block_count == 1 {
                let hint_name = self.string_interner.intern("optimization_hint");
                let hint_value = self.string_interner.intern("single_block");
                hints.push(HirAttribute {
                    name: hint_name,
                    args: vec![HirAttributeArg::Literal(HirLiteral::String(hint_value))],
                });
            }
        }

        hints
    }

    /// Lower a constructor, threading any class-level field defaults into
    /// `field_inits` so they execute at the top of the constructor body.
    ///
    /// Without this, a declaration-site default like
    /// ```haxe
    /// class Foo { var arr:Array<Int> = []; public function new() {} }
    /// ```
    /// would silently leave `arr` null — the default expression is parsed
    /// into `TypedField.initializer`, lowered to HIR via the field loop
    /// in `lower_class`, but never threaded into the constructor's
    /// execution. The MIR consumer at `hir_to_mir.rs:4128+` already
    /// knows how to emit a Store for each `HirFieldInit`; the missing
    /// piece was just populating the list.
    fn lower_constructor(
        &mut self,
        method: &TypedFunction,
        class_fields: &[crate::tast::node::TypedField],
    ) -> HirConstructor {
        let outer_method = self.pos_method.replace(method.symbol_id);
        let mut body = self.lower_block(&method.body);
        self.pos_method = outer_method;

        // Separate super() from source statements while preserving their order.
        let mut super_call = None;
        // super() may be inside a nested Block (the constructor body gets wrapped).
        // Scan both top-level and one-level-deep block statements.
        let stmts_to_scan: &mut Vec<HirStatement> = &mut body.statements;
        // If the body is a single Block expression, unwrap it
        if stmts_to_scan.len() == 1 {
            if let HirStatement::Expr(expr) = &stmts_to_scan[0] {
                if let HirExprKind::Block(inner_block) = &expr.kind {
                    // Replace body with the inner block's contents
                    let inner_stmts = inner_block.statements.clone();
                    *stmts_to_scan = inner_stmts;
                }
            }
        }
        // Scan all statements for super() call — it may not be the first
        // statement if the constructor has code before super()
        let mut super_call_idx = None;
        for (idx, stmt) in stmts_to_scan.iter().enumerate() {
            if let HirStatement::Expr(expr) = stmt {
                if let HirExprKind::Call { callee, args, .. } = &expr.kind {
                    if matches!(callee.kind, HirExprKind::Super) {
                        super_call = Some(HirSuperCall { args: args.clone() });
                        super_call_idx = Some(idx);
                        break;
                    }
                }
            }
        }
        // Split statements: those before super() go into pre_super_stmts,
        // the rest (after super is removed) go into body
        let pre_super_stmts = if let Some(idx) = super_call_idx {
            let pre = body.statements.drain(..idx).collect::<Vec<_>>();
            body.statements.remove(0); // remove the super call itself (now at index 0)
            pre
        } else {
            Vec::new()
        };

        // Collect declaration-site defaults for instance fields. Statics
        // are class-level (handled by global initialisation), and fields
        // without an initialiser are zero/null by default — no work needed.
        let field_inits: Vec<HirFieldInit> = class_fields
            .iter()
            .filter(|f| !f.is_static && f.initializer.is_some())
            .map(|f| HirFieldInit {
                field: f.symbol_id,
                value: self.lower_expression(f.initializer.as_ref().unwrap()),
            })
            .collect();

        HirConstructor {
            params: method
                .parameters
                .iter()
                .map(|p| self.lower_param(p))
                .collect(),
            super_call,
            field_inits,
            pre_super_stmts,
            body,
        }
    }

    /// Lower a statement
    fn lower_statement(&mut self, stmt: &TypedStatement) -> HirStatement {
        match stmt {
            TypedStatement::VarDeclaration {
                symbol_id,
                var_type,
                initializer,
                mutability,
                ..
            } => {
                use crate::tast::Mutability;
                let is_mutable = matches!(mutability, Mutability::Mutable);

                let var_name = self.get_symbol_name(*symbol_id);
                let init = initializer.as_ref().map(|e| {
                    match self.conversion_with_pos_infos(e, *var_type) {
                        Some(converted) => self.lower_expression(&converted),
                        None => self.lower_expression(e),
                    }
                });
                HirStatement::Let {
                    pattern: HirPattern::Variable {
                        name: var_name,
                        symbol: *symbol_id,
                    },
                    type_hint: Some(*var_type),
                    init,
                    is_mutable,
                }
            }
            TypedStatement::Expression {
                expression,
                source_location,
                ..
            } => {
                let mut hir_expr = self.lower_expression(expression);
                // Propagate statement source_location to the HIR expression when the
                // expression itself has no valid location (e.g., calls inside try blocks).
                if (!hir_expr.source_location.is_valid() || hir_expr.source_location.line == 0)
                    && source_location.is_valid()
                    && source_location.line > 0
                {
                    hir_expr.source_location = *source_location;
                }
                HirStatement::Expr(hir_expr)
            }
            TypedStatement::Return { value, .. } => {
                HirStatement::Return(value.as_ref().map(|e| self.lower_expression(e)))
            }
            TypedStatement::Break { target_loop, .. } => {
                // Use the SymbolId directly instead of converting to string
                HirStatement::Break(*target_loop)
            }
            TypedStatement::Continue { target_loop, .. } => {
                // Use the SymbolId directly
                HirStatement::Continue(*target_loop)
            }
            TypedStatement::Throw { exception, .. } => {
                HirStatement::Throw(self.lower_expression(exception))
            }
            TypedStatement::If {
                condition,
                then_branch,
                else_branch,
                ..
            } => HirStatement::If {
                condition: self.lower_expression(condition),
                then_branch: self.lower_block(std::slice::from_ref(then_branch)),
                else_branch: else_branch
                    .as_ref()
                    .map(|s| self.lower_block(std::slice::from_ref(&**s))),
            },
            TypedStatement::Switch {
                discriminant,
                cases,
                default_case,
                ..
            } => {
                let mut hir_cases = Vec::new();

                for case in cases {
                    // TAST TypedSwitchCase has case_value plus optional
                    // extra_case_values for `case A, B:` multi-value
                    // clauses. The HIR/MIR layer already dispatches
                    // on Vec<HirPattern> via OR-chaining — just need
                    // to fill the Vec.
                    let mut patterns = vec![self.lower_case_value_pattern(&case.case_value)];
                    for extra in &case.extra_case_values {
                        patterns.push(self.lower_case_value_pattern(extra));
                    }

                    let guard = case.guard.as_ref().map(|g| self.lower_expression(g));
                    let body = self.lower_statement_as_block(&case.body);

                    hir_cases.push(HirMatchCase {
                        patterns,
                        guard,
                        body,
                    });
                }

                // Add default case if present
                if let Some(default) = default_case {
                    hir_cases.push(HirMatchCase {
                        patterns: vec![HirPattern::Wildcard],
                        guard: None,
                        body: self.lower_block(std::slice::from_ref(&**default)),
                    });
                }

                HirStatement::Switch {
                    scrutinee: self.lower_expression(discriminant),
                    cases: hir_cases,
                }
            }
            TypedStatement::While {
                condition,
                body,
                do_while,
                ..
            } => {
                self.loop_labels.push(None);
                let hir_stmt = if *do_while {
                    let body = self.lower_block(std::slice::from_ref(body));
                    HirStatement::DoWhile {
                        label: None,
                        body,
                        condition: self.lower_expression(condition),
                    }
                } else {
                    HirStatement::While {
                        label: None,
                        condition: self.lower_expression(condition),
                        body: self.lower_block(std::slice::from_ref(body)),
                        continue_update: None,
                    }
                };
                self.loop_labels.pop();
                hir_stmt
            }
            TypedStatement::For {
                init,
                condition,
                update,
                body,
                ..
            } => {
                // Desugar for loop to while loop with separate continue_update
                let mut statements = Vec::new();

                // Add init statement if present
                if let Some(init) = init {
                    statements.push(self.lower_statement(init));
                }

                // Create while loop with update in continue_update (not body)
                self.loop_labels.push(None);
                let while_body = self.lower_block(std::slice::from_ref(body));
                let continue_update = update.as_ref().map(|upd| {
                    let update_stmt = HirStatement::Expr(self.lower_expression(upd));
                    HirBlock::new(vec![update_stmt], self.current_scope)
                });

                let while_stmt = HirStatement::While {
                    label: None,
                    condition: condition
                        .as_ref()
                        .map(|e| self.lower_expression(e))
                        .unwrap_or_else(|| self.make_bool_literal(true)),
                    body: while_body,
                    continue_update,
                };
                self.loop_labels.pop();

                statements.push(while_stmt);

                // Wrap in a block
                HirStatement::Expr(HirExpr::new(
                    HirExprKind::Block(HirBlock::new(statements, self.current_scope)),
                    self.get_void_type(),
                    self.current_lifetime,
                    stmt.source_location(),
                ))
            }
            TypedStatement::ForIn {
                value_var,
                key_var,
                iterable,
                body,
                ..
            } => {
                debug!(
                    " [tast_to_hir ForIn]: Creating HirStatement::ForIn from TypedStatement::ForIn"
                );
                debug!(
                    " [tast_to_hir ForIn]: value_var={:?}, key_var={:?}",
                    value_var, key_var
                );
                debug!(
                    " [tast_to_hir ForIn]: iterable.expr_type={:?}",
                    iterable.expr_type
                );
                self.loop_labels.push(None);

                // Create pattern from value_var and optional key_var
                let pattern = if let Some(key_var) = key_var {
                    // Key-value iteration: key => value
                    HirPattern::Tuple(vec![
                        HirPattern::Variable {
                            name: self.get_symbol_name(*key_var),
                            symbol: *key_var,
                        },
                        HirPattern::Variable {
                            name: self.get_symbol_name(*value_var),
                            symbol: *value_var,
                        },
                    ])
                } else {
                    // Simple iteration
                    HirPattern::Variable {
                        name: self.get_symbol_name(*value_var),
                        symbol: *value_var,
                    }
                };

                let iterator = self.lower_expression(iterable);
                let body = self.lower_block(std::slice::from_ref(body));
                let hir_stmt = self
                    .inline_abstract_for_in(&pattern, iterable, body.clone())
                    .unwrap_or(HirStatement::ForIn {
                        label: None,
                        pattern,
                        iterator,
                        body,
                    });
                self.loop_labels.pop();
                hir_stmt
            }
            TypedStatement::Try {
                body,
                catch_clauses,
                finally_block,
                ..
            } => {
                let hir_catches = catch_clauses
                    .iter()
                    .map(|c| HirCatchClause {
                        exception_type: c.exception_type,
                        exception_var: c.exception_variable,
                        body: self.lower_block(std::slice::from_ref(&c.body)),
                    })
                    .collect();

                HirStatement::TryCatch {
                    try_block: self.lower_block(std::slice::from_ref(body)),
                    catches: hir_catches,
                    finally_block: finally_block
                        .as_ref()
                        .map(|s| self.lower_block(std::slice::from_ref(&**s))),
                }
            }
            TypedStatement::Block { statements, .. } => HirStatement::Expr(HirExpr::new(
                HirExprKind::Block(self.lower_block(statements)),
                self.get_void_type(),
                self.current_lifetime,
                stmt.source_location(),
            )),
            TypedStatement::Assignment { target, value, .. } => {
                if let TypedExpressionKind::ArrayAccess { array, index } = &target.kind
                    && let Some(call) = self.class_map_set(target, array, index, value)
                {
                    return HirStatement::Expr(call);
                }
                // ARRAY ACCESS OVERLOADING: Check if target is array access with @:arrayAccess set method
                if let TypedExpressionKind::ArrayAccess { array, index } = &target.kind {
                    if let Some((set_method, _abstract_symbol)) =
                        self.find_array_access_method(array.expr_type, "set")
                    {
                        debug!(
                            ": Found array access set method for type {:?}: method symbol {:?}",
                            array.expr_type, set_method
                        );

                        // Rewrite array assignment to method call:  `a[i] = v` → `a.set(i, v)`
                        // Create arguments: [index, value]
                        let args = vec![(**index).clone(), value.clone()];

                        if let Some(inlined) = self.try_inline_abstract_method(
                            array,
                            set_method,
                            &args,
                            value.expr_type,
                            target.source_location,
                        ) {
                            debug!(": Successfully inlined array access set method!");
                            // Convert to expression statement
                            return HirStatement::Expr(inlined);
                        }
                        let call = self.call_abstract_method(
                            array,
                            set_method,
                            &args,
                            value.expr_type,
                            target.source_location,
                        );
                        return HirStatement::Expr(call);
                    }
                }

                if let TypedExpressionKind::FieldAccess {
                    object,
                    field_symbol,
                    is_optional: false,
                } = &target.kind
                    && let Some(call) =
                        self.resolve_operator_call(object, *field_symbol, Some(value), target)
                {
                    return HirStatement::Expr(call);
                }

                // Default: normal assignment
                HirStatement::Assign {
                    lhs: self.lower_lvalue(target),
                    rhs: self.lower_assigned_value(target, value),
                    op: None,
                }
            }
            TypedStatement::PatternMatch {
                value,
                patterns,
                source_location,
            } => {
                // Desugar pattern matching to a series of if-else statements
                // match value { pattern1 => body1, pattern2 => body2 } becomes:
                // let _match = value;
                // if (pattern1 matches _match) { body1 } else if (pattern2 matches _match) { body2 }

                self.desugar_pattern_match(value, patterns, *source_location)
            }
            _ => {
                // Use error recovery to continue processing
                self.make_error_stmt("Unsupported statement type", stmt.source_location())
            }
        }
    }

    /// Check if this method call should be mapped to a stdlib runtime function
    ///
    /// Returns (class_name, method_name, is_static) if this is a stdlib method
    fn get_stdlib_method_info(
        &self,
        receiver_type: TypeId,
        method_symbol: SymbolId,
    ) -> Option<(&'static str, &'static str, bool)> {
        // Get the method name from the symbol table
        let method_name = if let Some(symbol) = self.symbol_table.get_symbol(method_symbol) {
            self.string_interner.get(symbol.name)?
        } else {
            return None;
        };

        // Get the type name from the receiver type
        let type_table = self.type_table.borrow();
        let type_info = type_table.get(receiver_type)?;

        // Resolve the receiver's registered mapping key from the strongest
        // name the class symbol carries: @:native, then the qualified name,
        // then the simple name. What comes out is always the key the class
        // is registered under, so every lookup below is exact.
        let class_name: &'static str = match &type_info.kind {
            TypeKind::String => "String",
            TypeKind::Array { .. } => "Array",
            TypeKind::Class { symbol_id, .. } => {
                let class_info = self.symbol_table.get_symbol(*symbol_id)?;
                let native = class_info
                    .native_name
                    .and_then(|n| self.string_interner.get(n))
                    .and_then(|n| {
                        self.stdlib_mapping
                            .get_class_static_str(&n.replace("::", "."))
                    });
                let resolved = native
                    .or_else(|| {
                        class_info
                            .qualified_name
                            .and_then(|n| self.string_interner.get(n))
                            .and_then(|n| self.stdlib_mapping.get_class_static_str(n))
                    })
                    .or_else(|| {
                        self.string_interner
                            .get(class_info.name)
                            .and_then(|n| self.stdlib_mapping.get_class_static_str(n))
                    });
                match resolved {
                    Some(key) => key,
                    None => return None, // Not a stdlib class
                }
            }
            _ => return None, // Not a stdlib type
        };

        drop(type_table);

        // Determine if methods are static by checking the mapping
        // This replaces hardcoded matches!(class_name, "Math" | "Sys")
        let class_key = self.stdlib_mapping.class_key(class_name)?;
        let is_static = self.stdlib_mapping.class_has_static_methods(class_key);

        if self
            .stdlib_mapping
            .has_mapping(class_key, method_name, is_static)
        {
            // For method names, we need to use a leaked string for now
            // In production, we'd maintain a static registry
            let method_static: &'static str = Box::leak(method_name.to_string().into_boxed_str());

            Some((class_name, method_static, is_static))
        } else {
            None
        }
    }

    /// Lower an expression
    fn lower_expression(&mut self, expr: &TypedExpression) -> HirExpr {
        if let TypedExpressionKind::Variable { symbol_id } = &expr.kind {
            if self.call_callee != Some(expr as *const TypedExpression as usize) {
                if let Some(lambda) = self.enum_constructor_value(*symbol_id, expr) {
                    return lambda;
                }
            }
        }
        if let Some(call) = self.call_with_pos_infos(expr) {
            return self.lower_expression(&call);
        }
        let kind = match &expr.kind {
            TypedExpressionKind::Literal { value } => {
                HirExprKind::Literal(self.lower_literal(value))
            }
            TypedExpressionKind::Variable { symbol_id } => {
                // First check if this is a pre-evaluated inline variable (e.g., SOLAR_MASS = 4.0 * PI * PI).
                // Direct SymbolId lookup, then name-based fallback for cross-context references
                // where the TAST's SymbolId may differ from the one in inline_var_values
                // (e.g., the defining file was loaded from BLADE cache so its symbols got
                // renumbered, but the referring file still holds the original SymbolId).
                let inline_lookup = self.inline_var_values.get(symbol_id).cloned().or_else(|| {
                    let want = self.symbol_table.get_symbol(*symbol_id)?;
                    // Callable declarations do not inherit a same-named field's constant,
                    // nor does a local, which has no qualified name to tell it apart.
                    if matches!(
                        want.kind,
                        crate::tast::SymbolKind::Function | crate::tast::SymbolKind::EnumVariant
                    ) || (want.qualified_name.is_none() && !want.is_static())
                    {
                        return None;
                    }
                    if self
                        .string_interner
                        .get(want.name)
                        .is_none_or(str::is_empty)
                    {
                        return None;
                    }
                    // Prefer a matching qualified name; a candidate without one
                    // cannot be told apart, and constants rarely collide.
                    let want_qname = want.qualified_name;
                    self.inline_value_named(want.name, |sym| {
                        match (want_qname, sym.qualified_name) {
                            (Some(want), Some(cand)) => want == cand,
                            _ => true,
                        }
                    })
                });
                if let Some(literal) = inline_lookup {
                    return HirExpr {
                        bypass_accessors: false,
                        kind: HirExprKind::Literal(literal),
                        ty: expr.expr_type,
                        lifetime: LifetimeId::from_raw(1), // Static lifetime for constants
                        source_location: expr.source_location,
                    };
                }

                // Check if this variable is actually a static field reference
                // This happens when you access a static field without the class prefix
                // e.g., `SIZE` instead of `Main.SIZE` when inside class Main
                let mut inlined_static = None;

                if let Some(file) = &self.current_file {
                    // Look through all classes to find if this symbol is a static field
                    for class in &file.classes {
                        for field in &class.fields {
                            if field.symbol_id == *symbol_id && field.is_static {
                                // Only inline fields with `inline` modifier or `final` (immutable)
                                let should_inline = self
                                    .symbol_table
                                    .get_symbol(*symbol_id)
                                    .map_or(false, |s| s.is_inline())
                                    || field.mutability
                                        != crate::tast::symbols::Mutability::Mutable;
                                if should_inline {
                                    // A regex literal is an object built once, not a constant.
                                    if let Some(ref init_expr) = field.initializer {
                                        if let TypedExpressionKind::Literal { value } =
                                            &init_expr.kind
                                            && !matches!(
                                                value,
                                                LiteralValue::Regex(_)
                                                    | LiteralValue::RegexWithFlags { .. }
                                            )
                                        {
                                            let lowered = self.lower_literal(value);
                                            inlined_static = Some(HirExprKind::Literal(lowered));
                                        }
                                    }
                                }
                                break;
                            }
                        }
                        if inlined_static.is_some() {
                            break;
                        }
                    }
                }

                if let Some(hir_kind) = inlined_static {
                    hir_kind
                } else {
                    HirExprKind::Variable {
                        symbol: *symbol_id,
                        capture_mode: None, // TODO: Determine from context
                    }
                }
            }
            TypedExpressionKind::This { .. } => HirExprKind::This,
            TypedExpressionKind::Super { .. } => HirExprKind::Super,
            TypedExpressionKind::Null => HirExprKind::Null,
            TypedExpressionKind::FieldAccess {
                object,
                field_symbol,
                is_optional,
            } => {
                if *is_optional {
                    // The field itself is the scalar; the conditional around it is `Null<scalar>`.
                    let field_ty = self.optional_scalar_inner(expr.expr_type);
                    // Desugar obj?.field:
                    // - Simple objects (Variable): if (obj != null) obj.field else null
                    //   Safe to reference twice since variables are just register reads.
                    // - Complex objects: { var _tmp = obj; if (_tmp != null) _tmp.field else null }
                    //   Uses Let binding to avoid double-evaluation of conditionals.
                    let is_simple = matches!(object.kind, TypedExpressionKind::Variable { .. });

                    if is_simple {
                        let obj_expr = self.lower_expression(object);
                        let condition = HirExpr::new(
                            HirExprKind::Binary {
                                op: HirBinaryOp::Ne,
                                lhs: Box::new(obj_expr.clone()),
                                rhs: Box::new(self.make_null_literal()),
                            },
                            self.get_bool_type(),
                            self.current_lifetime,
                            expr.source_location,
                        );
                        let then_expr = HirExpr::new(
                            HirExprKind::Field {
                                object: Box::new(obj_expr),
                                field: *field_symbol,
                            },
                            field_ty,
                            self.current_lifetime,
                            expr.source_location,
                        );
                        HirExprKind::If {
                            condition: Box::new(condition),
                            then_expr: Box::new(then_expr),
                            else_expr: Box::new(self.make_null_literal()),
                        }
                    } else {
                        // Complex object: use Let binding
                        let obj_expr = self.lower_expression(object);
                        let (tmp_name, tmp_symbol) = self.gen_temp_var();
                        let tmp_var = HirExpr::new(
                            HirExprKind::Variable {
                                symbol: tmp_symbol,
                                capture_mode: None,
                            },
                            object.expr_type,
                            self.current_lifetime,
                            expr.source_location,
                        );
                        let let_stmt = HirStatement::Let {
                            pattern: HirPattern::Variable {
                                name: tmp_name,
                                symbol: tmp_symbol,
                            },
                            type_hint: Some(object.expr_type),
                            init: Some(obj_expr),
                            is_mutable: false,
                        };
                        let condition = HirExpr::new(
                            HirExprKind::Binary {
                                op: HirBinaryOp::Ne,
                                lhs: Box::new(tmp_var.clone()),
                                rhs: Box::new(self.make_null_literal()),
                            },
                            self.get_bool_type(),
                            self.current_lifetime,
                            expr.source_location,
                        );
                        let then_expr = HirExpr::new(
                            HirExprKind::Field {
                                object: Box::new(tmp_var),
                                field: *field_symbol,
                            },
                            field_ty,
                            self.current_lifetime,
                            expr.source_location,
                        );
                        let if_expr = HirExpr::new(
                            HirExprKind::If {
                                condition: Box::new(condition),
                                then_expr: Box::new(then_expr),
                                else_expr: Box::new(self.make_null_literal()),
                            },
                            expr.expr_type,
                            self.current_lifetime,
                            expr.source_location,
                        );
                        HirExprKind::Block(HirBlock::with_expr(
                            vec![let_stmt],
                            if_expr,
                            self.current_scope,
                        ))
                    }
                } else {
                    if let Some(call) =
                        self.resolve_operator_call(object, *field_symbol, None, expr)
                    {
                        return call;
                    }
                    HirExprKind::Field {
                        object: Box::new(self.lower_expression(object)),
                        field: *field_symbol,
                    }
                }
            }
            TypedExpressionKind::StaticFieldAccess {
                class_symbol,
                field_symbol,
            } => {
                // Math.hx declares PI with no initializer. The class and field are
                // matched by name because a symbol restored from the standard
                // library snapshot carries no qualified name.
                let named = |symbol: &SymbolId| {
                    self.symbol_table
                        .get_symbol(*symbol)
                        .and_then(|sy| self.string_interner.get(sy.name))
                };
                if named(class_symbol) == Some("Math") && named(field_symbol) == Some("PI") {
                    return HirExpr {
                        bypass_accessors: false,
                        kind: HirExprKind::Literal(HirLiteral::Float(std::f64::consts::PI)),
                        ty: expr.expr_type,
                        lifetime: LifetimeId::from_raw(1),
                        source_location: expr.source_location,
                    };
                }

                // First check pre-evaluated inline values (handles enum abstract fields and
                // static inline vars that were pre-computed by evaluate_inline_static_vars)
                let inline_literal =
                    self.inline_var_values
                        .get(field_symbol)
                        .cloned()
                        .or_else(|| {
                            // Fallback: match by resolved string name for cross-file inline vars.
                            let field = self.symbol_table.get_symbol(*field_symbol)?;
                            if matches!(
                                field.kind,
                                crate::tast::SymbolKind::Function
                                    | crate::tast::SymbolKind::EnumVariant
                            ) {
                                return None;
                            }
                            let want_qname = field.qualified_name;
                            self.inline_value_named(field.name, |sym| {
                                match (want_qname, sym.qualified_name) {
                                    (Some(want), Some(cand)) => want == cand,
                                    _ => true,
                                }
                            })
                        });
                if let Some(literal) = inline_literal {
                    if std::env::var_os("RAYZOR_GLOBALS_DEBUG").is_some() {
                        let fname = self
                            .symbol_table
                            .get_symbol(*field_symbol)
                            .and_then(|sy| self.string_interner.get(sy.name))
                            .unwrap_or("<?>");
                        eprintln!(
                            "[globals] STATIC-READ {} -> INLINED as {:?}",
                            fname, literal
                        );
                    }
                    return HirExpr {
                        bypass_accessors: false,
                        kind: HirExprKind::Literal(literal),
                        ty: expr.expr_type,
                        lifetime: LifetimeId::from_raw(1),
                        source_location: expr.source_location,
                    };
                }

                // Static fields with constant initializers should be inlined
                // For non-constant static fields, we would need global data storage
                let mut inlined_value = None;

                if let Some(file) = &self.current_file {
                    // Find the class or abstract by symbol
                    let field_iter: Vec<&crate::tast::node::TypedField> = file
                        .classes
                        .iter()
                        .filter(|c| c.symbol_id == *class_symbol)
                        .flat_map(|c| c.fields.iter())
                        .chain(
                            file.abstracts
                                .iter()
                                .filter(|a| a.symbol_id == *class_symbol)
                                .flat_map(|a| a.fields.iter()),
                        )
                        .collect();

                    for field in field_iter {
                        if field.symbol_id == *field_symbol && field.is_static {
                            let should_inline = self
                                .symbol_table
                                .get_symbol(*field_symbol)
                                .map_or(false, |s| s.is_inline())
                                || field.mutability != crate::tast::symbols::Mutability::Mutable;
                            if should_inline {
                                // A regex literal is an object built once, not a constant.
                                if let Some(ref init_expr) = field.initializer {
                                    if let TypedExpressionKind::Literal { value } = &init_expr.kind
                                        && !matches!(
                                            value,
                                            LiteralValue::Regex(_)
                                                | LiteralValue::RegexWithFlags { .. }
                                        )
                                    {
                                        inlined_value =
                                            Some(HirExprKind::Literal(self.lower_literal(value)));
                                    }
                                }
                            }
                            break;
                        }
                    }
                }

                if std::env::var_os("RAYZOR_GLOBALS_DEBUG").is_some() {
                    let fname = self
                        .symbol_table
                        .get_symbol(*field_symbol)
                        .and_then(|sy| self.string_interner.get(sy.name))
                        .unwrap_or("<?>");
                    eprintln!(
                        "[globals] STATIC-READ {} -> {}",
                        fname,
                        if inlined_value.is_some() {
                            "INLINED from current_file initializer"
                        } else {
                            "fallthrough to Variable"
                        }
                    );
                }
                if let Some(hir_kind) = inlined_value {
                    hir_kind
                } else {
                    // Fallback: treat as variable (may not work for all cases)
                    debug!(
                        "WARNING: Static field access without constant initializer may not work"
                    );
                    HirExprKind::Variable {
                        symbol: *field_symbol,
                        capture_mode: None,
                    }
                }
            }
            TypedExpressionKind::ArrayAccess { array, index } => {
                if let Some(method) = self
                    .erased_map_get(array.expr_type)
                    .or_else(|| self.class_map_access_method(array.expr_type, "get"))
                {
                    let mut call = expr.clone();
                    call.kind = TypedExpressionKind::MethodCall {
                        receiver: array.clone(),
                        method_symbol: method,
                        type_arguments: Vec::new(),
                        arguments: vec![(**index).clone()],
                        is_optional: false,
                    };
                    return self.lower_expression(&call);
                }
                // ARRAY ACCESS OVERLOADING: Check if array type has @:arrayAccess get method
                if let Some((get_method, _abstract_symbol)) =
                    self.find_array_access_method(array.expr_type, "get")
                {
                    debug!(
                        ": Found array access get method for type {:?}: method symbol {:?}",
                        array.expr_type, get_method
                    );

                    // Rewrite array access to method call:  `a[i]` → `a.get(i)`
                    // Then try to inline it using existing infrastructure
                    if let Some(inlined) = self.try_inline_abstract_method(
                        array,
                        get_method,
                        &[(**index).clone()],
                        expr.expr_type,
                        expr.source_location,
                    ) {
                        debug!(": Successfully inlined array access get method!");
                        return inlined;
                    }
                    return self.call_abstract_method(
                        array,
                        get_method,
                        &[(**index).clone()],
                        expr.expr_type,
                        expr.source_location,
                    );
                }

                // Default: convert to normal array index operation
                HirExprKind::Index {
                    object: Box::new(self.lower_expression(array)),
                    index: Box::new(self.lower_expression(index)),
                }
            }
            TypedExpressionKind::FunctionCall {
                function,
                type_arguments,
                arguments,
                ..
            } => {
                // `f(args)` on an abstract value calls its `@:op(a())` method.
                if let Some((method_symbol, owner, is_static, return_type)) =
                    self.find_call_operator_method(function.expr_type, arguments.len())
                {
                    let mut call = expr.clone();
                    call.expr_type = return_type;
                    call.kind = if is_static {
                        TypedExpressionKind::StaticMethodCall {
                            class_symbol: owner,
                            method_symbol,
                            arguments: std::iter::once((**function).clone())
                                .chain(arguments.iter().cloned())
                                .collect(),
                            type_arguments: Vec::new(),
                        }
                    } else {
                        TypedExpressionKind::MethodCall {
                            receiver: function.clone(),
                            method_symbol,
                            arguments: arguments.clone(),
                            type_arguments: Vec::new(),
                            is_optional: false,
                        }
                    };
                    return self.lower_expression(&call);
                }
                // Try to inline static abstract method calls like Color.fromInt(1)
                // where function is StaticFieldAccess(abstract_symbol, method_symbol)
                if let TypedExpressionKind::StaticFieldAccess {
                    class_symbol,
                    field_symbol,
                } = &function.kind
                {
                    if let Some(inlined) = self.try_inline_static_abstract_method(
                        *class_symbol,
                        *field_symbol,
                        arguments,
                        expr.expr_type,
                        expr.source_location,
                    ) {
                        return inlined;
                    }
                }

                // `Class.method(..)` reaches here as a FunctionCall over a
                // StaticFieldAccess. The callee lowers to a bare
                // `Variable{field_symbol}`, which drops the class, so record it
                // in the target — it is the one piece HIR could not otherwise
                // represent.
                let target = match &function.kind {
                    TypedExpressionKind::StaticFieldAccess {
                        class_symbol,
                        field_symbol,
                    } if self
                        .symbol_table
                        .get_symbol(*field_symbol)
                        .is_some_and(|symbol| symbol.kind == crate::tast::SymbolKind::Function) =>
                    {
                        CallTarget::Static {
                            class: *class_symbol,
                            method: *field_symbol,
                        }
                    }
                    _ => CallTarget::Function,
                };

                let outer_callee = self
                    .call_callee
                    .replace(&**function as *const TypedExpression as usize);
                let callee = self.lower_expression(function);
                self.call_callee = outer_callee;
                HirExprKind::Call {
                    target,
                    callee: Box::new(callee),
                    type_args: type_arguments.clone(),
                    args: arguments.iter().map(|a| self.lower_expression(a)).collect(),
                    is_method: false,
                }
            }
            TypedExpressionKind::MethodCall {
                receiver,
                method_symbol,
                type_arguments,
                arguments,
                is_optional,
            } => {
                if *is_optional {
                    // Desugar obj?.method(args) → { var _tmp = obj; if (_tmp != null) _tmp.method(args) else null }
                    let receiver_expr = self.lower_expression(receiver);
                    let (tmp_name, tmp_symbol) = self.gen_temp_var();
                    let tmp_var = HirExpr::new(
                        HirExprKind::Variable {
                            symbol: tmp_symbol,
                            capture_mode: None,
                        },
                        receiver.expr_type,
                        self.current_lifetime,
                        expr.source_location,
                    );
                    let let_stmt = HirStatement::Let {
                        pattern: HirPattern::Variable {
                            name: tmp_name,
                            symbol: tmp_symbol,
                        },
                        type_hint: Some(receiver.expr_type),
                        init: Some(receiver_expr),
                        is_mutable: false,
                    };
                    let condition = HirExpr::new(
                        HirExprKind::Binary {
                            op: HirBinaryOp::Ne,
                            lhs: Box::new(tmp_var.clone()),
                            rhs: Box::new(self.make_null_literal()),
                        },
                        self.get_bool_type(),
                        self.current_lifetime,
                        expr.source_location,
                    );

                    // Build the method call for the then-branch
                    let mut call_args = vec![tmp_var];
                    call_args.extend(arguments.iter().map(|a| self.lower_expression(a)));
                    let then_expr = HirExpr::new(
                        HirExprKind::Call {
                            target: CallTarget::Method {
                                method: *method_symbol,
                            },
                            callee: Box::new(HirExpr::new(
                                HirExprKind::Variable {
                                    symbol: *method_symbol,
                                    capture_mode: None,
                                },
                                expr.expr_type,
                                self.current_lifetime,
                                expr.source_location,
                            )),
                            type_args: type_arguments.clone(),
                            args: call_args,
                            is_method: true,
                        },
                        expr.expr_type,
                        self.current_lifetime,
                        expr.source_location,
                    );

                    let if_expr = HirExpr::new(
                        HirExprKind::If {
                            condition: Box::new(condition),
                            then_expr: Box::new(then_expr),
                            else_expr: Box::new(self.make_null_literal()),
                        },
                        expr.expr_type,
                        self.current_lifetime,
                        expr.source_location,
                    );
                    return HirExpr::new(
                        HirExprKind::Block(HirBlock::with_expr(
                            vec![let_stmt],
                            if_expr,
                            self.current_scope,
                        )),
                        expr.expr_type,
                        self.current_lifetime,
                        expr.source_location,
                    );
                }

                // `x.name(args)` on an abstract with no member `name` calls the
                // value its `@:op(a.b)` method returns for "name".
                if let Some(callee) =
                    self.resolve_operator_call(receiver, *method_symbol, None, expr)
                {
                    let ty = match self.type_table.borrow().get(callee.ty).map(|t| &t.kind) {
                        Some(TypeKind::Function { return_type, .. }) => *return_type,
                        _ => expr.expr_type,
                    };
                    let args = arguments.iter().map(|a| self.lower_expression(a)).collect();
                    return HirExpr::new(
                        HirExprKind::Call {
                            target: CallTarget::Function,
                            callee: Box::new(callee),
                            type_args: Vec::new(),
                            args,
                            is_method: false,
                        },
                        ty,
                        self.current_lifetime,
                        expr.source_location,
                    );
                }

                // Check if this is an abstract type method that should be inlined
                if let Some(inlined) = self.try_inline_abstract_method(
                    receiver,
                    *method_symbol,
                    arguments,
                    expr.expr_type,
                    expr.source_location,
                ) {
                    return inlined;
                }

                // Check if this is a stdlib method that should be mapped to runtime function
                if let Some((class_name, method_name, _is_static)) =
                    self.get_stdlib_method_info(receiver.expr_type, *method_symbol)
                {
                    let sig = MethodSignature {
                        class: class_name,
                        method: method_name,
                        is_static: _is_static,
                        is_constructor: false,
                        param_count: arguments.len(),
                    };

                    if let Some(_mapping) = self.stdlib_mapping.get(&sig) {
                        // Continue with normal lowering — actual runtime function call
                        // will be generated in MIR lowering based on the method signature
                    }
                }

                // Desugar method call to function call with receiver as first argument
                // receiver.method(args) becomes method(receiver, args)
                let receiver_expr = self.lower_expression(receiver);
                let mut call_args = vec![receiver_expr];
                for arg in arguments.iter() {
                    let lowered = self.lower_expression(arg);
                    // Class → Interface coercion at the method-call boundary.
                    // The typechecker accepts a class arg for an interface-typed
                    // parameter without inserting a Cast, leaving the HIR arg
                    // typed as the concrete class. MIR's Class→Interface Cast
                    // arm produces the fat pointer wrap — wrapping in a Cast
                    // here routes through it, fixing dispatch on the resulting
                    // value when stored (e.g. into Array<I>).
                    let promoted = self.maybe_promote_class_arg_to_interface(
                        lowered,
                        receiver.expr_type,
                        *method_symbol,
                        arguments
                            .iter()
                            .position(|a| std::ptr::eq(a, arg))
                            .unwrap_or(0),
                        expr.source_location,
                    );
                    call_args.push(promoted);
                }

                HirExprKind::Call {
                    target: CallTarget::Method {
                        method: *method_symbol,
                    },
                    callee: Box::new(HirExpr::new(
                        HirExprKind::Variable {
                            symbol: *method_symbol,
                            capture_mode: None,
                        },
                        expr.expr_type,
                        self.current_lifetime,
                        expr.source_location,
                    )),
                    type_args: type_arguments.clone(),
                    args: call_args,
                    is_method: true,
                }
            }
            TypedExpressionKind::MethodReference {
                receiver,
                method_symbol,
            } => HirExprKind::MethodReference {
                receiver: Box::new(self.lower_expression(receiver)),
                method_symbol: *method_symbol,
            },
            TypedExpressionKind::New {
                class_type,
                type_arguments,
                arguments,
                class_name: tast_class_name,
            } => {
                // Validate constructor exists and is accessible
                self.validate_constructor(*class_type, arguments.len(), expr.source_location);

                // Use class_name from TAST if available, otherwise extract from TypeId
                // (for cases where TypeId might be invalid, e.g., extern stdlib classes)
                let class_name = tast_class_name.or_else(|| {
                    self.type_table
                        .borrow()
                        .get(*class_type)
                        .and_then(|type_ref| {
                            if let crate::tast::TypeKind::Class { symbol_id, .. } = &type_ref.kind {
                                self.symbol_table.get_symbol(*symbol_id).map(|sym| sym.name)
                            } else {
                                None
                            }
                        })
                });

                // An abstract's constructor computes its value; MIR otherwise
                // discards the body and hands back the first argument unchanged.
                if let Some(value) =
                    self.try_expand_abstract_constructor(*class_type, arguments, expr.expr_type)
                {
                    return value;
                }
                if let Some(call) = self.call_abstract_constructor(
                    *class_type,
                    arguments,
                    expr.expr_type,
                    expr.source_location,
                ) {
                    return call;
                }

                HirExprKind::New {
                    class_type: *class_type,
                    type_args: type_arguments.clone(),
                    args: arguments.iter().map(|a| self.lower_expression(a)).collect(),
                    class_name,
                }
            }
            TypedExpressionKind::UnaryOp { operator, operand } => {
                if let Some(guarded) = self.lower_safe_navigation_write(expr) {
                    return guarded;
                }
                if let Some((method_symbol, abstract_symbol)) =
                    self.find_unary_operator_method(operand.expr_type, operator)
                {
                    let method = self.symbol_table.get_symbol(method_symbol);
                    let result_type = method
                        .and_then(|m| {
                            let table = self.type_table.borrow();
                            match &table.get(m.type_id)?.kind {
                                TypeKind::Function { return_type, .. } => Some(*return_type),
                                _ => None,
                            }
                        })
                        .unwrap_or(expr.expr_type);
                    let is_static = method.is_some_and(|m| {
                        m.flags.contains(crate::tast::symbols::SymbolFlags::STATIC)
                    });
                    // Use the ordinary call path for both inline and non-inline
                    // bodies. A failed inline must not discard the overload's
                    // side effects and execute the built-in operator instead.
                    let mut call = expr.clone();
                    call.expr_type = result_type;
                    call.kind = if is_static {
                        TypedExpressionKind::StaticMethodCall {
                            class_symbol: abstract_symbol,
                            method_symbol,
                            arguments: vec![(**operand).clone()],
                            type_arguments: Vec::new(),
                        }
                    } else {
                        TypedExpressionKind::MethodCall {
                            receiver: operand.clone(),
                            method_symbol,
                            arguments: Vec::new(),
                            type_arguments: Vec::new(),
                            is_optional: false,
                        }
                    };
                    return self.lower_expression(&call);
                }
                if let Some(updated) = self.lower_array_accessor_update(expr) {
                    return updated;
                }
                HirExprKind::Unary {
                    op: self.convert_unary_op(operator),
                    operand: Box::new(self.lower_expression(operand)),
                }
            }
            TypedExpressionKind::BinaryOp {
                left,
                operator,
                right,
            } => {
                if let Some(guarded) = self.lower_safe_navigation_write(expr) {
                    return guarded;
                }
                if let Some(coalesced) = self.lower_null_coal_assign(expr) {
                    return coalesced;
                }
                if *operator == BinaryOperator::Assign
                    && let TypedExpressionKind::FieldAccess {
                        object,
                        field_symbol,
                        is_optional: false,
                    } = &left.kind
                    && let Some(setter) =
                        self.inline_abstract_setter(object.expr_type, *field_symbol)
                {
                    let mut statements = Vec::new();
                    let target = self.bind_assignment_target(left, &mut statements);
                    let TypedExpressionKind::FieldAccess { object, .. } = &target.kind else {
                        unreachable!()
                    };
                    if let Some(result) = self.try_inline_abstract_method(
                        object,
                        setter,
                        &[(**right).clone()],
                        expr.expr_type,
                        expr.source_location,
                    ) {
                        return HirExpr::new(
                            HirExprKind::Block(HirBlock::with_expr(
                                statements,
                                result,
                                self.current_scope,
                            )),
                            expr.expr_type,
                            self.current_lifetime,
                            expr.source_location,
                        );
                    }
                }
                if *operator == BinaryOperator::Assign
                    && let TypedExpressionKind::FieldAccess {
                        object,
                        field_symbol,
                        is_optional: false,
                    } = &left.kind
                    && let Some(call) =
                        self.resolve_operator_call(object, *field_symbol, Some(right), expr)
                {
                    return call;
                }
                // ARRAY ACCESS OVERLOADING: Check if this is an assignment to array access with @:arrayAccess set method
                if *operator == BinaryOperator::Assign {
                    if let TypedExpressionKind::ArrayAccess { array, index } = &left.kind
                        && let Some(call) = self.class_map_set(expr, array, index, right)
                    {
                        return call;
                    }
                    if let TypedExpressionKind::ArrayAccess { array, index } = &left.kind {
                        if let Some((set_method, _abstract_symbol)) =
                            self.find_array_access_method(array.expr_type, "set")
                        {
                            // debug!(": Found array access set method in BinaryOp for type {:?}: method symbol {:?}",
                            //           array.expr_type, set_method);

                            // Rewrite array assignment to method call:  `a[i] = v` → `a.set(i, v)`
                            // Create arguments: [index, value]
                            let args = vec![(**index).clone(), (**right).clone()];

                            if let Some(inlined) = self.try_inline_abstract_method(
                                array,
                                set_method,
                                &args,
                                right.expr_type, // Return value is typically the assigned value
                                expr.source_location,
                            ) {
                                return inlined;
                            }
                            return self.call_abstract_method(
                                array,
                                set_method,
                                &args,
                                right.expr_type,
                                expr.source_location,
                            );
                        }
                    }
                }

                // OPERATOR OVERLOADING: rewrite `a OP b` to a method call when the
                // LHS type declares an @:op method, or the RHS declares one
                // marked @:commutative.
                //
                // EXCEPTION — SIMD vector arithmetic (SIMD4f + - * /): those @:op
                // methods are `@:native` markers with no runtime body; they are
                // designed to lower through the inline `Binary -> VectorBinOp` path in
                // hir_to_mir (see runtime_mapping register_simd4f_methods). Synthesizing
                // a MethodCall here instead mis-resolves `SIMD4f.add` to `Usize.add`
                // (integer add), which emits an invalid `iadd.f32` and traps. Skip the
                // @:op rewrite for SIMD vector arithmetic so it falls through to the
                // plain binary lowering, which hir_to_mir turns into a VectorBinOp once
                // it sees the vector-typed operand registers.
                // A field read through `@:op(a.b)` has the resolver's type.
                let left_type = self.resolved_type(left);
                let is_eq = matches!(operator, BinaryOperator::Eq | BinaryOperator::Ne);
                let (ln, rn) = (
                    is_eq && matches!(left.kind, TypedExpressionKind::Null),
                    is_eq && matches!(right.kind, TypedExpressionKind::Null),
                );
                let op_method = self
                    .find_binary_operator_method(
                        left_type,
                        right.expr_type,
                        operator,
                        false,
                        [ln, rn],
                    )
                    .map(|(method, owner, is_class)| (method, owner, is_class, false))
                    .or_else(|| {
                        let right_type = self.resolved_type(right);
                        self.find_binary_operator_method(
                            right_type,
                            left.expr_type,
                            operator,
                            true,
                            [rn, ln],
                        )
                        .map(|(method, owner, is_class)| (method, owner, is_class, true))
                    })
                    // A right operand's static operator applies in source order
                    // when the left operand converts to its first parameter.
                    .or_else(|| {
                        let right_type = self.resolved_type(right);
                        self.find_source_order_operator_method(
                            right_type,
                            left.expr_type,
                            right.expr_type,
                            operator,
                            [ln, rn],
                        )
                        .map(|(method, owner, is_class)| (method, owner, is_class, false))
                    })
                    // `a in b` is declared on the container, the right operand,
                    // and takes its operands in source order.
                    .or_else(|| {
                        if *operator != BinaryOperator::In {
                            return None;
                        }
                        let right_type = self.resolved_type(right);
                        self.find_binary_operator_method(
                            right_type,
                            left.expr_type,
                            operator,
                            false,
                            [false, false],
                        )
                        .map(|(method, owner, is_class)| (method, owner, is_class, false))
                    });
                let owner_name_id = op_method.as_ref().and_then(|(_, owner, _, _)| {
                    self.symbol_table.get_symbol(*owner).map(|s| s.name)
                });
                let skip_simd_vector_arith = matches!(
                    operator,
                    BinaryOperator::Add
                        | BinaryOperator::Sub
                        | BinaryOperator::Mul
                        | BinaryOperator::Div
                ) && owner_name_id
                    .and_then(|n| self.string_interner.get(n))
                    // Every SIMD width, not a pinned pair: the 256-bit types
                    // (SIMD8i32/SIMD32i8) need the same fall-through, and a
                    // list would have to be edited again for the next width.
                    .is_some_and(|n| n.starts_with("SIMD"));
                if let Some((method_symbol, _owner_symbol, is_class, swapped)) =
                    op_method.filter(|_| !skip_simd_vector_arith)
                {
                    let mut evaluation = Vec::new();
                    let (receiver, argument) = if swapped {
                        let left = self.bind_assignment_operand(left, &mut evaluation);
                        let right = self.bind_assignment_operand(right, &mut evaluation);
                        (right, left)
                    } else {
                        ((**left).clone(), (**right).clone())
                    };
                    let method_info = self.symbol_table.get_symbol(method_symbol);
                    let is_static = method_info.is_some_and(|m| {
                        m.flags.contains(crate::tast::symbols::SymbolFlags::STATIC)
                    });
                    let result_type = method_info
                        .and_then(|m| {
                            let table = self.type_table.borrow();
                            table.get(m.type_id).and_then(|t| match &t.kind {
                                TypeKind::Function { return_type, .. } => Some(*return_type),
                                _ => None,
                            })
                        })
                        .unwrap_or(expr.expr_type);
                    let scope = self.current_scope;
                    let lifetime = self.current_lifetime;
                    let wrap_result = |result| {
                        if swapped {
                            HirExpr::new(
                                HirExprKind::Block(HirBlock::with_expr(
                                    evaluation.clone(),
                                    result,
                                    scope,
                                )),
                                result_type,
                                lifetime,
                                expr.source_location,
                            )
                        } else {
                            result
                        }
                    };
                    if self.native_abstract_operators.contains(&method_symbol) {
                        let params = method_info
                            .and_then(|m| {
                                self.type_table.borrow().get(m.type_id).and_then(|t| {
                                    if let TypeKind::Function { params, .. } = &t.kind {
                                        Some(params.clone())
                                    } else {
                                        None
                                    }
                                })
                            })
                            .unwrap_or_default();
                        let mut lhs = self.lower_expression(&receiver);
                        let mut rhs = self.lower_expression(&argument);
                        if is_static {
                            if let Some(ty) = params.first() {
                                lhs = self.coerce_parameter_argument(
                                    lhs,
                                    *ty,
                                    expr.source_location,
                                    false,
                                );
                            }
                        }
                        if let Some(ty) = params.get(usize::from(is_static)) {
                            rhs = self.coerce_parameter_argument(
                                rhs,
                                *ty,
                                expr.source_location,
                                false,
                            );
                        }
                        return wrap_result(HirExpr::new(
                            HirExprKind::Binary {
                                op: self.convert_binary_op(operator),
                                lhs: Box::new(lhs),
                                rhs: Box::new(rhs),
                            },
                            result_type,
                            lifetime,
                            expr.source_location,
                        ));
                    }
                    if is_static {
                        if !is_class {
                            if let Some(inlined) = self.try_inline_generic_static_operator(
                                _owner_symbol,
                                method_symbol,
                                &[receiver.clone(), argument.clone()],
                                result_type,
                                expr.source_location,
                            ) {
                                return wrap_result(inlined);
                            }
                        }
                        let synthesized = TypedExpression {
                            expr_type: result_type,
                            kind: TypedExpressionKind::StaticMethodCall {
                                class_symbol: _owner_symbol,
                                method_symbol,
                                arguments: vec![receiver.clone(), argument.clone()],
                                type_arguments: vec![],
                            },
                            usage: expr.usage,
                            lifetime_id: expr.lifetime_id,
                            source_location: expr.source_location,
                            metadata: expr.metadata.clone(),
                        };
                        return wrap_result(self.lower_expression(&synthesized));
                    }
                    if !is_class {
                        // Abstract: try inline first (existing path); fall through if not inlinable.
                        if let Some(inlined) = self.try_inline_abstract_method(
                            &receiver,
                            method_symbol,
                            std::slice::from_ref(&argument),
                            result_type,
                            expr.source_location,
                        ) {
                            return wrap_result(inlined);
                        }
                    }

                    // Class (or abstract that didn't inline): synthesize a TypedExpression
                    // of kind `MethodCall` and recurse — that way we go through the *same*
                    // lowering path as a real `a.method(b)` call (stdlib mapping, drop
                    // tracking, monomorphization all work without divergence).
                    //
                    // The method return type takes precedence over the TAST
                    // expression type, which may still be a primitive default.
                    let synthesized = TypedExpression {
                        expr_type: result_type,
                        kind: TypedExpressionKind::MethodCall {
                            receiver: Box::new(receiver),
                            method_symbol,
                            arguments: vec![argument],
                            type_arguments: vec![],
                            is_optional: false,
                        },
                        usage: expr.usage,
                        lifetime_id: expr.lifetime_id,
                        source_location: expr.source_location,
                        metadata: expr.metadata.clone(),
                    };
                    return wrap_result(self.lower_expression(&synthesized));
                }

                let base_op = Self::compound_assignment_operator(operator);
                if let Some(base_op) = base_op {
                    let mut statements = Vec::new();
                    let target = self.bind_assignment_target(left, &mut statements);
                    let mut binary = expr.clone();
                    binary.kind = TypedExpressionKind::BinaryOp {
                        left: Box::new(target.clone()),
                        operator: base_op,
                        right: right.clone(),
                    };
                    let mut assignment = expr.clone();
                    assignment.kind = TypedExpressionKind::BinaryOp {
                        left: Box::new(target),
                        operator: BinaryOperator::Assign,
                        right: Box::new(binary),
                    };
                    let result = self.lower_expression(&assignment);
                    return HirExpr::new(
                        HirExprKind::Block(HirBlock::with_expr(
                            statements,
                            result,
                            self.current_scope,
                        )),
                        expr.expr_type,
                        self.current_lifetime,
                        expr.source_location,
                    );
                }

                match operator {
                    BinaryOperator::Assign => {
                        let mut statements = Vec::new();
                        let target = self.bind_assignment_target(left, &mut statements);
                        statements.push(HirStatement::Assign {
                            lhs: self.lower_lvalue(&target),
                            rhs: self.lower_assigned_value(&target, right),
                            op: None,
                        });
                        HirExprKind::Block(HirBlock::new(statements, self.current_scope))
                    }
                    BinaryOperator::NullCoal => {
                        // Desugar `lhs ?? rhs` into `if (lhs != null) lhs else rhs`
                        // For non-nullable primitives (Int, Float, Bool), always return LHS
                        let is_non_nullable = {
                            let type_table = self.type_table.borrow();
                            type_table.get(left.expr_type).map_or(false, |t| {
                                matches!(t.kind, TypeKind::Int | TypeKind::Float | TypeKind::Bool)
                            })
                        };
                        if is_non_nullable {
                            // Primitive types can never be null, just return LHS
                            return self.lower_expression(left);
                        }

                        // For Optional{primitive} (Null<Int>, Null<Float>, Null<Bool>),
                        // keep as NullCoalesce op — MIR handler unboxes in pass-through
                        let is_optional_prim = {
                            let type_table = self.type_table.borrow();
                            type_table.get(left.expr_type).map_or(false, |t| {
                                if let TypeKind::Optional { inner_type } = &t.kind {
                                    type_table.get(*inner_type).map_or(false, |it| {
                                        matches!(
                                            it.kind,
                                            TypeKind::Int | TypeKind::Float | TypeKind::Bool
                                        )
                                    })
                                } else {
                                    false
                                }
                            })
                        };
                        if is_optional_prim {
                            let lhs_expr = self.lower_expression(left);
                            let rhs_expr = self.lower_expression(right);
                            // The MIR builds the value as this type.
                            let untyped = matches!(
                                self.type_table
                                    .borrow()
                                    .get(expr.expr_type)
                                    .map(|t| &t.kind),
                                None | Some(TypeKind::Dynamic | TypeKind::Unknown | TypeKind::Void)
                            );
                            let result_type = if untyped {
                                right.expr_type
                            } else {
                                expr.expr_type
                            };
                            return HirExpr::new(
                                HirExprKind::Binary {
                                    op: HirBinaryOp::NullCoalesce,
                                    lhs: Box::new(lhs_expr),
                                    rhs: Box::new(rhs_expr),
                                },
                                result_type,
                                self.current_lifetime,
                                expr.source_location,
                            );
                        }

                        // Reference types: `{ var t = lhs; t != null ? t : rhs }`,
                        // evaluating lhs once.
                        let mut statements = Vec::new();
                        let lhs_init = self.lower_expression(left);
                        let lhs_expr = self.bind_hir_operand(lhs_init, &mut statements);
                        let rhs_expr = self.lower_expression(right);
                        let null_expr = self.make_null_literal();
                        let condition = HirExpr::new(
                            HirExprKind::Binary {
                                op: HirBinaryOp::Ne,
                                lhs: Box::new(lhs_expr.clone()),
                                rhs: Box::new(null_expr),
                            },
                            self.get_bool_type(),
                            self.current_lifetime,
                            expr.source_location,
                        );
                        let choice = HirExpr::new(
                            HirExprKind::If {
                                condition: Box::new(condition),
                                then_expr: Box::new(lhs_expr),
                                else_expr: Box::new(rhs_expr),
                            },
                            expr.expr_type,
                            self.current_lifetime,
                            expr.source_location,
                        );
                        HirExprKind::Block(HirBlock::with_expr(
                            statements,
                            choice,
                            self.current_scope,
                        ))
                    }
                    _ => {
                        // Regular binary operators
                        HirExprKind::Binary {
                            op: self.convert_binary_op(operator),
                            lhs: Box::new(self.lower_expression(left)),
                            rhs: Box::new(self.lower_expression(right)),
                        }
                    }
                }
            }
            TypedExpressionKind::Cast {
                expression,
                target_type,
                cast_kind,
            } => {
                use CastKind;
                if let Some(converted) = self.conversion_with_pos_infos(expression, *target_type) {
                    return self.lower_expression(&converted);
                }
                // `cast` or `(e : T)` of a class instance to an interface it
                // implements, or to an abstract over one, is the implicit upcast
                // to that interface.
                if matches!(cast_kind, CastKind::Unsafe | CastKind::Checked) {
                    if let Some(iface) =
                        self.interface_upcast_target(expression.expr_type, *target_type)
                    {
                        let value = self.lower_expression(expression);
                        return HirExpr::new(
                            HirExprKind::Cast {
                                expr: Box::new(value),
                                target: iface,
                                is_safe: true,
                                is_checked: false,
                            },
                            iface,
                            expr.lifetime_id,
                            expr.source_location,
                        );
                    }
                }
                HirExprKind::Cast {
                    expr: Box::new(self.lower_expression(expression)),
                    target: *target_type,
                    is_safe: !matches!(cast_kind, CastKind::Unsafe),
                    is_checked: matches!(cast_kind, CastKind::Explicit),
                }
            }
            TypedExpressionKind::Conditional {
                condition,
                then_expr,
                else_expr,
            } => HirExprKind::If {
                condition: Box::new(self.lower_expression(condition)),
                then_expr: Box::new(self.lower_expression(then_expr)),
                else_expr: Box::new(
                    else_expr
                        .as_ref()
                        .map(|e| self.lower_expression(e))
                        .unwrap_or_else(|| self.make_null_literal()),
                ),
            },
            TypedExpressionKind::FunctionLiteral {
                parameters,
                body,
                return_type: _,
            } => {
                // Compute captured variables from the lambda body
                let param_symbols: std::collections::BTreeSet<_> =
                    parameters.iter().map(|p| p.symbol_id).collect();

                let captures = self.compute_captures(body, &param_symbols);

                debug!(
                    "DEBUG TAST->HIR: Lambda has {} parameters, found {} captures",
                    parameters.len(),
                    captures.len()
                );
                for capture in &captures {
                    debug!("  Captured symbol: {:?}", capture.symbol);
                }

                let mut statements = self.param_default_guards(parameters);
                let mut hir_body = self.lower_statements_as_expr(body);
                if let HirExprKind::Block(block) = &mut hir_body.kind {
                    statements.append(&mut block.statements);
                    block.statements = statements;
                }
                HirExprKind::Lambda {
                    params: parameters.iter().map(|p| self.lower_param(p)).collect(),
                    body: Box::new(hir_body),
                    captures,
                }
            }
            TypedExpressionKind::ArrayLiteral { elements } => HirExprKind::Array {
                elements: elements.iter().map(|e| self.lower_expression(e)).collect(),
            },
            TypedExpressionKind::ObjectLiteral { fields, .. } => HirExprKind::ObjectLiteral {
                fields: fields
                    .iter()
                    .map(|f| (f.name.clone(), self.lower_expression(&f.value)))
                    .collect(),
            },
            TypedExpressionKind::MapLiteral { entries } => {
                if let Some(built) = self.class_map_literal(expr, entries) {
                    return built;
                }
                HirExprKind::Map {
                    entries: entries
                        .iter()
                        .map(|entry| {
                            (
                                self.lower_expression(&entry.key),
                                self.lower_expression(&entry.value),
                            )
                        })
                        .collect(),
                }
            }
            TypedExpressionKind::Block {
                statements,
                scope_id,
            } => {
                let live = Self::live_len(statements);
                let hir_block = HirBlock {
                    statements: statements[..live]
                        .iter()
                        .map(|s| self.lower_statement(s))
                        .collect(),
                    expr: None, // Block expression result handled separately
                    scope: *scope_id,
                };
                HirExprKind::Block(hir_block)
            }
            TypedExpressionKind::StringInterpolation { parts } => {
                // Desugar string interpolation to concatenation
                // "Hello ${name}!" becomes "Hello " + name + "!"
                // This simplifies later optimization and code generation

                if parts.is_empty() {
                    return HirExpr::new(
                        HirExprKind::Literal(HirLiteral::String(self.intern_str(""))),
                        self.get_string_type(),
                        self.current_lifetime,
                        expr.source_location,
                    );
                }

                // A lone `'$x'` is still a String, and `'$x$y'` concatenates
                // rather than adds: seed the chain with "" so the leading
                // value goes through the concatenation's conversion.
                let leading_expression = matches!(
                    parts.as_slice(),
                    [StringInterpolationPart::Expression(_)]
                        | [
                            StringInterpolationPart::Expression(_),
                            StringInterpolationPart::Expression(_),
                            ..
                        ]
                );
                let mut result = leading_expression.then(|| {
                    HirExpr::new(
                        HirExprKind::Literal(HirLiteral::String(self.intern_str(""))),
                        self.get_string_type(),
                        self.current_lifetime,
                        expr.source_location,
                    )
                });

                for part in parts {
                    let part_expr = match part {
                        StringInterpolationPart::String(s) => {
                            HirExpr::new(
                                HirExprKind::Literal(HirLiteral::String(self.intern_str(s))),
                                expr.expr_type, // Use the expression's string type
                                self.current_lifetime,
                                expr.source_location,
                            )
                        }
                        StringInterpolationPart::Expression(e) => {
                            // TODO: Add toString() conversion if needed
                            self.lower_expression(e)
                        }
                    };

                    result = match result {
                        None => Some(part_expr),
                        Some(left) => {
                            // Create concatenation: left + part_expr
                            Some(HirExpr::new(
                                HirExprKind::Binary {
                                    op: HirBinaryOp::Add, // String concatenation
                                    lhs: Box::new(left),
                                    rhs: Box::new(part_expr),
                                },
                                self.get_string_type(),
                                self.current_lifetime,
                                expr.source_location,
                            ))
                        }
                    };
                }

                result.map(|e| e.kind).unwrap_or_else(|| {
                    HirExprKind::Literal(HirLiteral::String(self.intern_str("")))
                })
            }
            TypedExpressionKind::ArrayComprehension {
                for_parts,
                expression,
                element_type,
            } => {
                // Desugar array comprehension to a loop that builds an array
                self.desugar_array_comprehension(for_parts, expression, *element_type)
            }
            TypedExpressionKind::MapComprehension {
                for_parts,
                key_expr,
                value_expr,
                ..
            } => self.desugar_map_comprehension(for_parts, key_expr, value_expr, expr.expr_type),
            TypedExpressionKind::Return { value } => {
                // Return as an expression creates a block that never returns normally
                let return_stmt =
                    HirStatement::Return(value.as_ref().map(|v| self.lower_expression(v)));
                let block = HirBlock {
                    statements: vec![return_stmt],
                    expr: None,
                    scope: self.current_scope,
                };
                HirExprKind::Block(block)
            }
            TypedExpressionKind::Break => {
                // Break as an expression
                let break_stmt = HirStatement::Break(None); // TODO: Handle labeled breaks
                let block = HirBlock {
                    statements: vec![break_stmt],
                    expr: None,
                    scope: self.current_scope,
                };
                HirExprKind::Block(block)
            }
            TypedExpressionKind::Continue => {
                // Continue as an expression
                let continue_stmt = HirStatement::Continue(None); // TODO: Handle labeled continues
                let block = HirBlock {
                    statements: vec![continue_stmt],
                    expr: None,
                    scope: self.current_scope,
                };
                HirExprKind::Block(block)
            }
            TypedExpressionKind::Switch {
                discriminant,
                cases,
                default_case,
            } => {
                // Check if any case has constructor patterns (enum matching)
                // Note: guards and variable bindings are handled in the if-else chain path
                // Helper that also recognises Or-of-constructors so
                // `case A(id) | B(id):` routes through the
                // constructor-pattern compilation path (and not the
                // value-equality if-else chain, which can't match enum
                // constructors at all). Recursion handles nested Ors.
                fn pattern_contains_constructor(p: &parser::Pattern) -> bool {
                    match p {
                        parser::Pattern::Constructor { .. } => true,
                        parser::Pattern::Or(alts) => alts.iter().any(pattern_contains_constructor),
                        _ => false,
                    }
                }
                let has_constructor_patterns = cases.iter().any(|case| {
                    matches!(
                        &case.case_value.kind,
                        TypedExpressionKind::PatternPlaceholder { pattern, .. }
                            if pattern_contains_constructor(pattern)
                    )
                    || matches!(
                        &case.case_value.kind,
                        TypedExpressionKind::FunctionCall { function, .. }
                            if matches!(&function.kind, TypedExpressionKind::Variable { symbol_id }
                                if self.symbol_table.get_symbol(*symbol_id)
                                    .map(|s| s.kind == crate::tast::symbols::SymbolKind::EnumVariant)
                                    .unwrap_or(false))
                    ) || matches!(
                        &case.case_value.kind,
                        TypedExpressionKind::Variable { symbol_id }
                            if self.symbol_table.get_symbol(*symbol_id)
                                .map(|s| s.kind == crate::tast::symbols::SymbolKind::EnumVariant)
                                .unwrap_or(false)
                    )
                });

                if has_constructor_patterns {
                    // Switch-as-expression: capture each case's result via a temp
                    // variable so the surrounding block evaluates to the matched
                    // case's body. The MIR switch lowerer inserts phi nodes for
                    // variables modified across cases (mirrors the if/else path).
                    let scrutinee_expr = self.lower_expression(discriminant);
                    let result_type = expr.expr_type;
                    let (result_name, result_symbol) = self.gen_temp_var();

                    let mut statements: Vec<HirStatement> = Vec::new();

                    // Build a type-appropriate default for the temp's initial
                    // value. `null` only roundtrips through pointer / Optional
                    // types; for primitive result types (Int / Float / Bool)
                    // the load/store machinery treats the register as a value
                    // type and a stored null pointer would be misinterpreted
                    // on read (manifests as SIGSEGV in any switch-as-expression
                    // whose result type is a bare primitive — every constructor
                    // case binds correctly but the final read of the temp blows
                    // up because the temp's register was never re-typed).
                    let init_expr = {
                        use crate::tast::core::TypeKind;
                        let type_table = self.type_table.borrow();
                        let is_single = |kind: &TypeKind| match kind {
                            TypeKind::Abstract { symbol_id, .. } => {
                                self.symbol_table.get_symbol(*symbol_id).is_some_and(|s| {
                                    crate::tast::core::is_haxe_std_type(
                                        s,
                                        self.string_interner,
                                        &["Single"],
                                    )
                                })
                            }
                            _ => false,
                        };
                        match type_table.get(result_type).map(|t| &t.kind) {
                            Some(kind) if is_single(kind) => HirExpr::new(
                                HirExprKind::Literal(HirLiteral::Float(0.0)),
                                result_type,
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            ),
                            Some(TypeKind::Int) => HirExpr::new(
                                HirExprKind::Literal(HirLiteral::Int(0)),
                                result_type,
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            ),
                            Some(TypeKind::Float) => HirExpr::new(
                                HirExprKind::Literal(HirLiteral::Float(0.0)),
                                result_type,
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            ),
                            Some(TypeKind::Bool) => HirExpr::new(
                                HirExprKind::Literal(HirLiteral::Bool(false)),
                                result_type,
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            ),
                            _ => HirExpr::new(
                                HirExprKind::Null,
                                result_type,
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            ),
                        }
                    };
                    statements.push(HirStatement::Let {
                        pattern: HirPattern::Variable {
                            name: result_name.clone(),
                            symbol: result_symbol,
                        },
                        type_hint: Some(result_type),
                        init: Some(init_expr),
                        is_mutable: true,
                    });

                    let mut hir_cases = Vec::new();

                    for case in cases {
                        let outer_subject = self.pattern_subject.replace(discriminant.expr_type);
                        let mut patterns = vec![self.lower_case_value_pattern(&case.case_value)];
                        for extra in &case.extra_case_values {
                            patterns.push(self.lower_case_value_pattern(extra));
                        }
                        self.pattern_subject = outer_subject;
                        let body = self.lower_case_body_to_assign(&case.body, result_symbol);

                        hir_cases.push(HirMatchCase {
                            patterns,
                            guard: case.guard.as_ref().map(|g| self.lower_expression(g)),
                            body,
                        });
                    }

                    if let Some(default) = default_case {
                        let default_expr = self.lower_expression(default);
                        let assign = HirStatement::Assign {
                            lhs: HirLValue::Variable(result_symbol),
                            rhs: default_expr,
                            op: None,
                        };
                        hir_cases.push(HirMatchCase {
                            patterns: vec![HirPattern::Wildcard],
                            guard: None,
                            body: HirBlock {
                                statements: vec![assign],
                                expr: None,
                                scope: self.current_scope,
                            },
                        });
                    }

                    statements.push(HirStatement::Switch {
                        scrutinee: scrutinee_expr,
                        cases: hir_cases,
                    });

                    let result_read = HirExpr {
                        bypass_accessors: false,
                        kind: HirExprKind::Variable {
                            symbol: result_symbol,
                            capture_mode: None,
                        },
                        ty: result_type,
                        lifetime: self.current_lifetime,
                        source_location: expr.source_location,
                    };

                    let block = HirBlock {
                        statements,
                        expr: Some(Box::new(result_read)),
                        scope: self.current_scope,
                    };

                    HirExprKind::Block(block)
                } else {
                    // Value matching with optional guards: convert to if-then-else chain
                    let mut discriminant_expr = self.lower_expression(discriminant);
                    // Every case tests the scrutinee's one value: anything but a
                    // plain read is evaluated once into a temporary.
                    let discriminant_let = if matches!(
                        discriminant_expr.kind,
                        HirExprKind::Variable { .. }
                            | HirExprKind::Literal(_)
                            | HirExprKind::This
                            | HirExprKind::Null
                    ) {
                        None
                    } else {
                        let (name, symbol) = self.gen_temp_var();
                        let ty = discriminant_expr.ty;
                        let location = discriminant_expr.source_location;
                        let init = std::mem::replace(
                            &mut discriminant_expr,
                            HirExpr::new(
                                HirExprKind::Variable {
                                    symbol,
                                    capture_mode: None,
                                },
                                ty,
                                self.current_lifetime,
                                location,
                            ),
                        );
                        Some(HirStatement::Let {
                            pattern: HirPattern::Variable { name, symbol },
                            type_hint: Some(ty),
                            init: Some(init),
                            is_mutable: false,
                        })
                    };
                    let mut current_expr = default_case
                        .as_ref()
                        .map(|expr| self.lower_expression(expr))
                        .unwrap_or_else(|| self.make_null_literal());

                    // Build if-then-else chain from right to left
                    for case in cases.iter().rev() {
                        let case_body = self.lower_case_body_to_expr(&case.body, expr.expr_type);

                        // Extract variable bindings for PatternPlaceholder cases
                        let var_bindings: Vec<(InternedString, SymbolId)> =
                            if let TypedExpressionKind::PatternPlaceholder {
                                variable_bindings,
                                ..
                            } = &case.case_value.kind
                            {
                                variable_bindings.clone()
                            } else {
                                vec![]
                            };

                        // Determine condition based on case type
                        // Only a real wildcard is one. `Null` used to count
                        // here, which made a literal `case null:` swallow every
                        // case after it; the wildcard patterns now say
                        // PatternPlaceholder and Null means null.
                        let is_wildcard = matches!(
                            &case.case_value.kind,
                            TypedExpressionKind::PatternPlaceholder { .. }
                        );

                        // Unconditional wildcard (no guard): the body always runs,
                        // so emitting `if true { body } else { previous }` would
                        // leave the else-branch in the CFG as dead code. For non-void
                        // functions whose cases all `return`, that dead else block
                        // contains the merge-point's `ret void`, which Cranelift then
                        // codegens as invalid instructions (SIGILL at runtime). Skip
                        // the `if` wrapper entirely — make the wildcard body the new
                        // current_expr and continue. Pattern variable bindings (if any)
                        // are wired up by the var_bindings branch below.
                        if is_wildcard && case.guard.is_none() {
                            if !var_bindings.is_empty() {
                                let mut stmts = Vec::new();
                                for (name, sym) in &var_bindings {
                                    stmts.push(HirStatement::Let {
                                        pattern: HirPattern::Variable {
                                            name: *name,
                                            symbol: *sym,
                                        },
                                        type_hint: None,
                                        init: Some(discriminant_expr.clone()),
                                        is_mutable: false,
                                    });
                                }
                                current_expr = HirExpr::new(
                                    HirExprKind::Block(HirBlock {
                                        statements: stmts,
                                        expr: Some(Box::new(case_body)),
                                        scope: self.current_scope,
                                    }),
                                    expr.expr_type,
                                    self.current_lifetime,
                                    SourceLocation::unknown(),
                                );
                            } else {
                                current_expr = case_body;
                            }
                            continue;
                        }

                        let condition = if is_wildcard {
                            // Wildcard with guard: condition is the guard expression
                            self.lower_expression(case.guard.as_ref().expect("guard checked above"))
                        } else {
                            // Literal value match. For `case A, B:`
                            // build `disc == A || disc == B || …` so
                            // every alternate routes to this branch.
                            let case_value = self.lower_expression(&case.case_value);
                            let mut eq_condition = HirExpr::new(
                                HirExprKind::Binary {
                                    lhs: Box::new(discriminant_expr.clone()),
                                    op: crate::ir::hir::HirBinaryOp::Eq,
                                    rhs: Box::new(case_value),
                                },
                                self.get_bool_type(),
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            );
                            for extra in &case.extra_case_values {
                                let extra_v = self.lower_expression(extra);
                                let extra_eq = HirExpr::new(
                                    HirExprKind::Binary {
                                        lhs: Box::new(discriminant_expr.clone()),
                                        op: crate::ir::hir::HirBinaryOp::Eq,
                                        rhs: Box::new(extra_v),
                                    },
                                    self.get_bool_type(),
                                    self.current_lifetime,
                                    SourceLocation::unknown(),
                                );
                                eq_condition = HirExpr::new(
                                    HirExprKind::Binary {
                                        lhs: Box::new(eq_condition),
                                        op: crate::ir::hir::HirBinaryOp::Or,
                                        rhs: Box::new(extra_eq),
                                    },
                                    self.get_bool_type(),
                                    self.current_lifetime,
                                    SourceLocation::unknown(),
                                );
                            }

                            // If there's a guard, combine with AND
                            if let Some(ref guard) = case.guard {
                                let guard_expr = self.lower_expression(guard);
                                HirExpr::new(
                                    HirExprKind::Binary {
                                        lhs: Box::new(eq_condition),
                                        op: crate::ir::hir::HirBinaryOp::And,
                                        rhs: Box::new(guard_expr),
                                    },
                                    self.get_bool_type(),
                                    self.current_lifetime,
                                    SourceLocation::unknown(),
                                )
                            } else {
                                eq_condition
                            }
                        };

                        let if_expr = HirExpr::new(
                            HirExprKind::If {
                                condition: Box::new(condition),
                                then_expr: Box::new(case_body),
                                else_expr: Box::new(current_expr),
                            },
                            expr.expr_type,
                            self.current_lifetime,
                            SourceLocation::unknown(),
                        );

                        // If there are variable bindings, wrap in a block that
                        // binds each pattern variable to the discriminant
                        if !var_bindings.is_empty() {
                            let mut stmts = Vec::new();
                            for (name, sym) in &var_bindings {
                                stmts.push(HirStatement::Let {
                                    pattern: HirPattern::Variable {
                                        name: *name,
                                        symbol: *sym,
                                    },
                                    type_hint: None,
                                    init: Some(discriminant_expr.clone()),
                                    is_mutable: false,
                                });
                            }
                            current_expr = HirExpr::new(
                                HirExprKind::Block(HirBlock {
                                    statements: stmts,
                                    expr: Some(Box::new(if_expr)),
                                    scope: self.current_scope,
                                }),
                                expr.expr_type,
                                self.current_lifetime,
                                SourceLocation::unknown(),
                            );
                        } else {
                            current_expr = if_expr;
                        }
                    }

                    match discriminant_let {
                        Some(let_stmt) => HirExprKind::Block(HirBlock {
                            statements: vec![let_stmt],
                            expr: Some(Box::new(current_expr)),
                            scope: self.current_scope,
                        }),
                        None => current_expr.kind,
                    }
                }
            }
            TypedExpressionKind::Throw { expression } => {
                // Throw as an expression creates a block that throws
                let throw_expr = self.lower_expression(expression);
                let throw_stmt = HirStatement::Throw(throw_expr);
                let block = HirBlock {
                    statements: vec![throw_stmt],
                    expr: None,
                    scope: self.current_scope,
                };
                HirExprKind::Block(block)
            }
            TypedExpressionKind::Try {
                try_expr,
                catch_clauses,
                finally_block,
            } => {
                // Lower try-catch-finally expression to HIR
                let try_body = self.lower_expression(try_expr);
                let catch_handlers = catch_clauses
                    .iter()
                    .map(|clause| {
                        // Lower the catch body
                        let body = match &clause.body {
                            TypedStatement::Expression { expression, .. } => {
                                self.lower_expression(expression)
                            }
                            _ => {
                                let stmt = self.lower_statement(&clause.body);
                                // Wrap statement in a block expression
                                HirExpr::new(
                                    HirExprKind::Block(HirBlock {
                                        statements: vec![stmt],
                                        expr: None,
                                        scope: self.current_scope,
                                    }),
                                    self.get_void_type(),
                                    self.current_lifetime,
                                    SourceLocation::unknown(),
                                )
                            }
                        };

                        crate::ir::hir::HirCatchHandler {
                            exception_var: clause.exception_variable,
                            exception_type: clause.exception_type,
                            guard: clause
                                .filter
                                .as_ref()
                                .map(|f| Box::new(self.lower_expression(f))),
                            body: Box::new(body),
                        }
                    })
                    .collect();

                let finally_expr = finally_block
                    .as_ref()
                    .map(|f| Box::new(self.lower_expression(f)));

                HirExprKind::TryCatch {
                    try_expr: Box::new(try_body),
                    catch_handlers,
                    finally_expr,
                }
            }
            TypedExpressionKind::StaticMethodCall {
                class_symbol,
                method_symbol,
                type_arguments,
                arguments,
            } => {
                // Preserve runtime type values; only a named type has a
                // compile-time target for TypeCheck.
                let class_name = self
                    .symbol_table
                    .get_symbol(*class_symbol)
                    .and_then(|s| self.string_interner.get(s.name))
                    .map(|s| s.to_string());
                let method_name = self
                    .symbol_table
                    .get_symbol(*method_symbol)
                    .and_then(|s| self.string_interner.get(s.name))
                    .map(|s| s.to_string());
                if matches!(class_name.as_deref(), Some("Std"))
                    && matches!(method_name.as_deref(), Some("is") | Some("isOfType"))
                    && arguments.len() == 2
                {
                    let value_hir = self.lower_expression(&arguments[0]);
                    let target_hir = self.lower_expression(&arguments[1]);
                    if let Some(expected) = self
                        .named_type_value(&target_hir)
                        .filter(|_| !self.is_type_value_expr(&value_hir))
                    {
                        HirExprKind::TypeCheck {
                            expr: Box::new(value_hir),
                            expected,
                        }
                    } else {
                        HirExprKind::RuntimeTypeCheck {
                            expr: Box::new(value_hir),
                            expected_expr: Box::new(target_hir),
                        }
                    }
                } else {
                    // Try to inline static abstract methods (e.g., Color.fromInt(1))
                    if let Some(inlined) = self.try_inline_static_abstract_method(
                        *class_symbol,
                        *method_symbol,
                        arguments,
                        expr.expr_type,
                        expr.source_location,
                    ) {
                        return inlined;
                    }

                    // Preserve class context in the callee to avoid collisions on
                    // short method names (e.g., Std.random vs Math.random).
                    let class_type = self
                        .symbol_table
                        .get_symbol(*class_symbol)
                        .map(|s| s.type_id)
                        .unwrap_or_else(|| self.get_dynamic_type());
                    let method_type = self
                        .symbol_table
                        .get_symbol(*method_symbol)
                        .map(|s| s.type_id)
                        .unwrap_or(expr.expr_type);

                    HirExprKind::Call {
                        target: CallTarget::Static {
                            class: *class_symbol,
                            method: *method_symbol,
                        },
                        callee: Box::new(HirExpr::new(
                            HirExprKind::Field {
                                object: Box::new(HirExpr::new(
                                    HirExprKind::Variable {
                                        symbol: *class_symbol,
                                        capture_mode: None,
                                    },
                                    class_type,
                                    expr.lifetime_id,
                                    expr.source_location,
                                )),
                                field: *method_symbol,
                            },
                            method_type,
                            expr.lifetime_id,
                            expr.source_location,
                        )),
                        type_args: type_arguments.clone(),
                        args: arguments
                            .iter()
                            .map(|arg| self.lower_expression(arg))
                            .collect(),
                        is_method: false, // Static methods are regular function calls
                    }
                }
            }
            TypedExpressionKind::PatternPlaceholder {
                pattern,
                source_location,
                ..
            } => {
                // Complex patterns (object, type, enum constructor, array rest) are
                // not yet compiled to decision trees. For now, lower as a wildcard
                // match (null) so the switch case compiles. This is semantically a
                // placeholder — proper pattern compilation is future work.
                HirExprKind::Null
            }
            TypedExpressionKind::StaticFieldAccess {
                class_symbol,
                field_symbol,
            } => {
                // Static field access is a variable reference to the field symbol
                HirExprKind::Variable {
                    symbol: *field_symbol,
                    capture_mode: None,
                }
            }
            TypedExpressionKind::While {
                condition,
                then_expr,
            } => {
                // While loops as expressions: wrap in a block with a while statement
                let cond = self.lower_expression(condition);
                let body_expr = self.lower_expression(then_expr);
                let while_stmt = HirStatement::While {
                    label: None,
                    condition: cond,
                    body: HirBlock {
                        statements: vec![HirStatement::Expr(body_expr)],
                        expr: None,
                        scope: self.current_scope,
                    },
                    continue_update: None,
                };
                HirExprKind::Block(HirBlock {
                    statements: vec![while_stmt],
                    expr: None,
                    scope: self.current_scope,
                })
            }
            TypedExpressionKind::For {
                variable,
                iterable,
                body,
            } => {
                let _iter_expr = self.lower_expression(iterable);
                let body_expr = self.lower_expression(body);
                let while_stmt = HirStatement::While {
                    label: None,
                    condition: self.make_bool_literal(true),
                    body: HirBlock {
                        statements: vec![HirStatement::Expr(body_expr)],
                        expr: None,
                        scope: self.current_scope,
                    },
                    continue_update: None,
                };
                HirExprKind::Block(HirBlock {
                    statements: vec![while_stmt],
                    expr: None,
                    scope: self.current_scope,
                })
            }
            TypedExpressionKind::ForIn {
                value_var,
                key_var,
                iterable,
                body,
            } => {
                let _iter_expr = self.lower_expression(iterable);
                let body_expr = self.lower_expression(body);
                let while_stmt = HirStatement::While {
                    label: None,
                    condition: self.make_bool_literal(true),
                    body: HirBlock {
                        statements: vec![HirStatement::Expr(body_expr)],
                        expr: None,
                        scope: self.current_scope,
                    },
                    continue_update: None,
                };
                HirExprKind::Block(HirBlock {
                    statements: vec![while_stmt],
                    expr: None,
                    scope: self.current_scope,
                })
            }
            TypedExpressionKind::Is {
                expression,
                check_type,
            } => {
                let inner = self.lower_expression(expression);
                HirExprKind::TypeCheck {
                    expr: Box::new(inner),
                    expected: *check_type,
                }
            }
            TypedExpressionKind::Meta {
                metadata,
                expression,
            } => {
                let mut lowered = self.lower_expression(expression);
                if metadata.iter().any(|meta| {
                    self.string_interner
                        .get(meta.name)
                        .is_some_and(|name| name.trim_start_matches(':') == "bypassAccessor")
                }) {
                    lowered.bypass_accessors = true;
                }
                return lowered;
            }
            TypedExpressionKind::MacroExpression {
                macro_symbol,
                arguments,
            } => {
                // Macro expression — lower as a function call
                HirExprKind::Call {
                    target: CallTarget::Function,
                    callee: Box::new(HirExpr::new(
                        HirExprKind::Variable {
                            symbol: *macro_symbol,
                            capture_mode: None,
                        },
                        expr.expr_type,
                        expr.lifetime_id,
                        expr.source_location,
                    )),
                    type_args: Vec::new(),
                    args: arguments
                        .iter()
                        .map(|arg| self.lower_expression(arg))
                        .collect(),
                    is_method: false,
                }
            }
            TypedExpressionKind::CompilerSpecific { target, code, args } => {
                let target_str = self
                    .string_interner
                    .get(*target)
                    .unwrap_or("unknown")
                    .to_string();
                let code_expr = self.lower_expression(code);
                let hir_args = args.iter().map(|a| self.lower_expression(a)).collect();
                HirExprKind::InlineCode {
                    target: target_str,
                    code: Box::new(code_expr),
                    args: hir_args,
                }
            }
            // Handle remaining expression types with error recovery
            _ => {
                let error_msg = self.get_expression_type_name(&expr.kind);
                // Use error recovery but still return a valid HIR node
                return self.make_error_expr(&error_msg, expr.source_location);
            }
        };

        HirExpr::new(kind, expr.expr_type, expr.lifetime_id, expr.source_location)
    }

    /// Lower a block of statements
    fn lower_block(&mut self, statements: &[TypedStatement]) -> HirBlock {
        // Debug: Print statement types
        for (i, stmt) in statements.iter().enumerate() {
            let stmt_type = match stmt {
                TypedStatement::VarDeclaration { .. } => "VarDeclaration",
                TypedStatement::Assignment { .. } => "Assignment",
                TypedStatement::Expression { .. } => "Expression",
                TypedStatement::Return { .. } => "Return",
                TypedStatement::If { .. } => "If",
                TypedStatement::While { .. } => "While",
                TypedStatement::For { .. } => "For",
                TypedStatement::Break { .. } => "Break",
                TypedStatement::Continue { .. } => "Continue",
                TypedStatement::Block { .. } => "Block",
                _ => "Other",
            };
            // debug!(" TAST statement {}: {}", i, stmt_type);
        }

        // Statements after an unconditional exit never run; lowering them
        // would let a dead `return` replace the live one's value.
        let live = Self::live_len(statements);
        let hir_stmts: Vec<_> = statements[..live]
            .iter()
            .map(|s| self.lower_statement(s))
            .collect();

        // Debug: Print HIR statement types
        for (i, stmt) in hir_stmts.iter().enumerate() {
            let stmt_type = match stmt {
                HirStatement::Let { .. } => "Let",
                HirStatement::Assign { .. } => "Assign",
                HirStatement::Expr(_) => "Expr",
                HirStatement::Return(_) => "Return",
                HirStatement::Break(_) => "Break",
                HirStatement::Continue(_) => "Continue",
                _ => "Other",
            };
            // debug!(" HIR statement {}: {}", i, stmt_type);
        }

        HirBlock::new(hir_stmts, self.current_scope)
    }

    // Helper methods...

    /// How many of `statements` can run: up to and including the first
    /// unconditional exit.
    fn live_len(statements: &[TypedStatement]) -> usize {
        statements
            .iter()
            .position(Self::exits_unconditionally)
            .map_or(statements.len(), |exit| exit + 1)
    }

    /// A `return`, `throw`, `break` or `continue` statement.
    fn exits_unconditionally(statement: &TypedStatement) -> bool {
        match statement {
            TypedStatement::Return { .. }
            | TypedStatement::Throw { .. }
            | TypedStatement::Break { .. }
            | TypedStatement::Continue { .. } => true,
            TypedStatement::Expression { expression, .. } => matches!(
                expression.kind,
                TypedExpressionKind::Return { .. }
                    | TypedExpressionKind::Throw { .. }
                    | TypedExpressionKind::Break
                    | TypedExpressionKind::Continue
            ),
            _ => false,
        }
    }

    fn lower_pattern(&mut self, pattern: &TypedPattern) -> HirPattern {
        match pattern {
            TypedPattern::Variable { symbol_id, .. } => HirPattern::Variable {
                name: self.get_symbol_name(*symbol_id),
                symbol: *symbol_id,
            },
            TypedPattern::Wildcard { .. } => HirPattern::Wildcard,
            TypedPattern::Literal { value, .. } => {
                HirPattern::Literal(self.lower_expression_as_literal(value))
            }
            TypedPattern::Constructor {
                constructor, args, ..
            } => {
                // Extract enum type from constructor symbol
                HirPattern::Constructor {
                    // TODO: Get actual enum type from constructor symbol
                    enum_type: self.lookup_enum_type_from_constructor(*constructor),
                    variant: self.get_symbol_name(*constructor),
                    fields: args.iter().map(|f| self.lower_pattern(f)).collect(),
                }
            }
            // TAST doesn't have Tuple pattern, handle via Array
            TypedPattern::Array { elements, rest, .. } => HirPattern::Array {
                elements: elements.iter().map(|e| self.lower_pattern(e)).collect(),
                rest: rest.as_ref().map(|r| Box::new(self.lower_pattern(r))),
            },
            TypedPattern::Object { fields, .. } => {
                HirPattern::Object {
                    fields: fields
                        .iter()
                        .map(|f| {
                            (
                                self.intern_str(&f.field_name),
                                self.lower_pattern(&f.pattern),
                            )
                        })
                        .collect(),
                    rest: false, // TODO: Extract from pattern
                }
            }
            // TAST doesn't have Or pattern directly
            TypedPattern::Guard { pattern, guard } => HirPattern::Guard {
                pattern: Box::new(self.lower_pattern(pattern)),
                condition: self.lower_expression(guard),
            },
            TypedPattern::Extractor { .. } => {
                // Extractor patterns need special handling
                HirPattern::Wildcard
            }
        }
    }

    fn compound_assignment_operator(operator: &BinaryOperator) -> Option<BinaryOperator> {
        match operator {
            BinaryOperator::AddAssign => Some(BinaryOperator::Add),
            BinaryOperator::SubAssign => Some(BinaryOperator::Sub),
            BinaryOperator::MulAssign => Some(BinaryOperator::Mul),
            BinaryOperator::DivAssign => Some(BinaryOperator::Div),
            BinaryOperator::AndAssign => Some(BinaryOperator::BitAnd),
            BinaryOperator::OrAssign => Some(BinaryOperator::BitOr),
            BinaryOperator::XorAssign => Some(BinaryOperator::BitXor),
            BinaryOperator::ShlAssign => Some(BinaryOperator::Shl),
            BinaryOperator::ShrAssign => Some(BinaryOperator::Shr),
            BinaryOperator::UshrAssign => Some(BinaryOperator::Ushr),
            BinaryOperator::ModAssign => Some(BinaryOperator::Mod),
            _ => None,
        }
    }

    fn bind_hir_operand(&mut self, init: HirExpr, statements: &mut Vec<HirStatement>) -> HirExpr {
        let (name, symbol) = self.gen_temp_var();
        let reference = HirExpr::new(
            HirExprKind::Variable {
                symbol,
                capture_mode: None,
            },
            init.ty,
            init.lifetime,
            init.source_location,
        );
        statements.push(HirStatement::Let {
            pattern: HirPattern::Variable { name, symbol },
            type_hint: Some(init.ty),
            init: Some(init),
            is_mutable: false,
        });
        reference
    }

    fn bind_hir_assignment_target(
        &mut self,
        mut target: HirExpr,
        statements: &mut Vec<HirStatement>,
    ) -> HirExpr {
        match &mut target.kind {
            HirExprKind::Field { object, .. } => {
                **object = self.bind_hir_operand((**object).clone(), statements);
            }
            HirExprKind::Index { object, index } => {
                **object = self.bind_hir_operand((**object).clone(), statements);
                **index = self.bind_hir_operand((**index).clone(), statements);
            }
            _ => {}
        }
        target
    }

    fn inline_abstract_setter(&self, receiver_ty: TypeId, field: SymbolId) -> Option<SymbolId> {
        let table = self.type_table.borrow();
        let TypeKind::Abstract { symbol_id, .. } = &table.get(receiver_ty)?.kind else {
            return None;
        };
        let declaration = self
            .current_file?
            .abstracts
            .iter()
            .find(|a| a.symbol_id == *symbol_id)?;
        let property = declaration.fields.iter().find(|f| f.symbol_id == field)?;
        let crate::tast::PropertyAccessor::Method(name) = property.property_access.as_ref()?.setter
        else {
            return None;
        };
        declaration
            .methods
            .iter()
            .find(|m| {
                m.name == name
                    && self
                        .symbol_table
                        .get_symbol(m.symbol_id)
                        .is_some_and(|s| s.is_inline())
            })
            .map(|m| m.symbol_id)
    }

    fn is_scalar_abstract(&self, ty: TypeId) -> bool {
        let table = self.type_table.borrow();
        let Some(TypeKind::Abstract {
            underlying: Some(underlying),
            ..
        }) = table.get(ty).map(|t| &t.kind)
        else {
            return false;
        };
        matches!(
            table.get(*underlying).map(|t| &t.kind),
            Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool)
        )
    }

    fn lower_array_accessor_update(&mut self, expr: &TypedExpression) -> Option<HirExpr> {
        let TypedExpressionKind::UnaryOp { operator, operand } = &expr.kind else {
            return None;
        };
        let (binary_op, postfix) = match operator {
            UnaryOperator::PreInc => (BinaryOperator::Add, false),
            UnaryOperator::PostInc => (BinaryOperator::Add, true),
            UnaryOperator::PreDec => (BinaryOperator::Sub, false),
            UnaryOperator::PostDec => (BinaryOperator::Sub, true),
            _ => return None,
        };
        let TypedExpressionKind::ArrayAccess { array, .. } = &operand.kind else {
            return None;
        };
        self.find_array_access_method(array.expr_type, "get")?;
        self.find_array_access_method(array.expr_type, "set")?;

        // Bind the address and getter once, then write through the setter.
        let mut statements = Vec::new();
        let target = self.bind_assignment_target(operand, &mut statements);
        let current = self.bind_assignment_operand(&target, &mut statements);
        let mut one = expr.clone();
        one.expr_type = self.get_int_type();
        one.kind = TypedExpressionKind::Literal {
            value: LiteralValue::Int(1),
        };
        let mut next = expr.clone();
        next.expr_type = operand.expr_type;
        next.kind = TypedExpressionKind::BinaryOp {
            left: Box::new(current.clone()),
            operator: binary_op,
            right: Box::new(one),
        };
        let next = self.bind_assignment_operand(&next, &mut statements);
        let mut assignment = expr.clone();
        assignment.expr_type = operand.expr_type;
        assignment.kind = TypedExpressionKind::BinaryOp {
            left: Box::new(target),
            operator: BinaryOperator::Assign,
            right: Box::new(next.clone()),
        };
        statements.push(HirStatement::Expr(self.lower_expression(&assignment)));
        let result = self.lower_expression(if postfix { &current } else { &next });
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(statements, result, self.current_scope)),
            expr.expr_type,
            self.current_lifetime,
            expr.source_location,
        ))
    }

    /// Bind the address operands before evaluating the RHS or reading the target.
    fn bind_assignment_target(
        &mut self,
        target: &TypedExpression,
        statements: &mut Vec<HirStatement>,
    ) -> TypedExpression {
        let mut target = target.clone();
        match &mut target.kind {
            TypedExpressionKind::FieldAccess { object, .. } => {
                **object = if self.is_scalar_abstract(object.expr_type) {
                    self.bind_assignment_target(object, statements)
                } else {
                    self.bind_assignment_operand(object, statements)
                };
            }
            TypedExpressionKind::ArrayAccess { array, index } => {
                **array = self.bind_assignment_operand(array, statements);
                **index = self.bind_assignment_operand(index, statements);
            }
            _ => {}
        }
        target
    }

    fn bind_assignment_operand(
        &mut self,
        operand: &TypedExpression,
        statements: &mut Vec<HirStatement>,
    ) -> TypedExpression {
        // Preserve super's direct parent dispatch when binding assignment targets.
        if matches!(operand.kind, TypedExpressionKind::Super { .. }) {
            return operand.clone();
        }
        let init = self.lower_expression(operand);
        let (name, symbol) = self.gen_temp_var();
        statements.push(HirStatement::Let {
            pattern: HirPattern::Variable { name, symbol },
            type_hint: Some(operand.expr_type),
            init: Some(init),
            is_mutable: false,
        });
        let mut reference = operand.clone();
        reference.kind = TypedExpressionKind::Variable { symbol_id: symbol };
        reference
    }

    /// `a ??= b`, parsed as `a = a ?? b` with both `a` at one location:
    /// `{ var t = a; t == null ? { var v = b; a = v; v } : t }`, the target's
    /// receiver and index bound once, so `a` is read once and written only
    /// when null. A `Null<T>` slot of a type parameter keeps the plain form.
    fn lower_null_coal_assign(&mut self, expr: &TypedExpression) -> Option<HirExpr> {
        let TypedExpressionKind::BinaryOp {
            left: target,
            operator: BinaryOperator::Assign,
            right,
        } = &expr.kind
        else {
            return None;
        };
        let TypedExpressionKind::BinaryOp {
            left: read,
            operator: BinaryOperator::NullCoal,
            right: value,
        } = &right.kind
        else {
            return None;
        };
        if !target.source_location.is_valid() || read.source_location != target.source_location {
            return None;
        }
        let generic = {
            let table = self.type_table.borrow();
            let inner = match table.get(target.expr_type).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => *inner_type,
                _ => target.expr_type,
            };
            matches!(
                table.get(inner).map(|t| &t.kind),
                Some(TypeKind::TypeParameter { .. })
            )
        };
        if generic {
            return None;
        }
        let (scope, lifetime, location) = (
            self.current_scope,
            self.current_lifetime,
            expr.source_location,
        );
        let mut statements = Vec::new();
        let target = self.bind_assignment_target(target, &mut statements);
        let current = self.lower_expression(&target);
        let current = self.bind_hir_operand(current, &mut statements);

        let mut store = Vec::new();
        let stored = self.bind_assignment_operand(value, &mut store);
        let mut assign = expr.clone();
        assign.kind = TypedExpressionKind::BinaryOp {
            left: Box::new(target.clone()),
            operator: BinaryOperator::Assign,
            right: Box::new(stored.clone()),
        };
        assign.expr_type = target.expr_type;
        store.push(HirStatement::Expr(self.lower_expression(&assign)));
        let stored = self.lower_expression(&stored);
        let assigned = HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(store, stored, scope)),
            value.expr_type,
            lifetime,
            location,
        );

        let is_null = HirExpr::new(
            HirExprKind::Binary {
                op: HirBinaryOp::Eq,
                lhs: Box::new(current.clone()),
                rhs: Box::new(self.make_null_literal()),
            },
            self.get_bool_type(),
            lifetime,
            location,
        );
        let choice = HirExpr::new(
            HirExprKind::If {
                condition: Box::new(is_null),
                then_expr: Box::new(assigned),
                else_expr: Box::new(current),
            },
            target.expr_type,
            lifetime,
            location,
        );
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(statements, choice, scope)),
            expr.expr_type,
            lifetime,
            location,
        ))
    }

    /// `o?.f = v`, `o?.f op= v`, `o?.f++`: the write happens only when `o`
    /// is not null.
    fn lower_safe_navigation_write(&mut self, expr: &TypedExpression) -> Option<HirExpr> {
        let target = match &expr.kind {
            TypedExpressionKind::BinaryOp { left, operator, .. }
                if *operator == BinaryOperator::Assign
                    || Self::compound_assignment_operator(operator).is_some() =>
            {
                left
            }
            TypedExpressionKind::UnaryOp {
                operator:
                    UnaryOperator::PreInc
                    | UnaryOperator::PostInc
                    | UnaryOperator::PreDec
                    | UnaryOperator::PostDec,
                operand,
            } => operand,
            _ => return None,
        };
        let TypedExpressionKind::FieldAccess {
            object,
            field_symbol,
            is_optional: true,
        } = &target.kind
        else {
            return None;
        };
        let mut statements = Vec::new();
        let receiver = self.bind_assignment_operand(object, &mut statements);
        let mut field = (**target).clone();
        field.kind = TypedExpressionKind::FieldAccess {
            object: Box::new(receiver.clone()),
            field_symbol: *field_symbol,
            is_optional: false,
        };
        let mut write = expr.clone();
        match &mut write.kind {
            TypedExpressionKind::BinaryOp { left, .. } => **left = field,
            TypedExpressionKind::UnaryOp { operand, .. } => **operand = field,
            _ => return None,
        }
        let condition = HirExpr::new(
            HirExprKind::Binary {
                op: HirBinaryOp::Ne,
                lhs: Box::new(self.lower_expression(&receiver)),
                rhs: Box::new(self.make_null_literal()),
            },
            self.get_bool_type(),
            self.current_lifetime,
            expr.source_location,
        );
        let guarded = HirExpr::new(
            HirExprKind::If {
                condition: Box::new(condition),
                then_expr: Box::new(self.lower_expression(&write)),
                else_expr: Box::new(self.make_null_literal()),
            },
            expr.expr_type,
            self.current_lifetime,
            expr.source_location,
        );
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(statements, guarded, self.current_scope)),
            expr.expr_type,
            self.current_lifetime,
            expr.source_location,
        ))
    }

    fn lower_lvalue(&mut self, expr: &TypedExpression) -> HirLValue {
        match &expr.kind {
            TypedExpressionKind::Variable { symbol_id } => HirLValue::Variable(*symbol_id),
            TypedExpressionKind::FieldAccess {
                object,
                field_symbol,
                ..
            } => HirLValue::Field {
                object: Box::new(self.lower_expression(object)),
                field: *field_symbol,
            },
            TypedExpressionKind::ArrayAccess { array, index } => HirLValue::Index {
                object: Box::new(self.lower_expression(array)),
                index: Box::new(self.lower_expression(index)),
            },
            TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => {
                // Static field assignment: treat as Variable so MIR lowering
                // stores to the global via global_symbol_map lookup.
                HirLValue::Variable(*field_symbol)
            }
            TypedExpressionKind::This { .. } => {
                // In an abstract, `this` IS the underlying value, bound to param 0
                // (SymbolId 0) in MIR — `HirExprKind::This` reads exactly
                // symbol_map[SymbolId(0)]. `this = x` rebinds that register; the
                // abstract underlying is by-value (by_ref:false), so the SSA rebind
                // is the correct (and only) semantics — there is no caller aliasing.
                // Fixes the in-method-body form of abstract `this = x` (e.g. Haxe's
                // Int64.new) which previously hit "Invalid assignment target".
                HirLValue::Variable(SymbolId::from_raw(0))
            }
            _ => {
                self.add_error("Invalid assignment target", expr.source_location);
                // Return invalid symbol - this will be caught during validation
                HirLValue::Variable(SymbolId::invalid())
            }
        }
    }

    /// The right side of an assignment. In a method of an abstract over
    /// Dynamic, `this` holds a box as Dynamic does, so a typed value assigned
    /// to it converts through the abstract.
    fn lower_assigned_value(
        &mut self,
        target: &TypedExpression,
        value: &TypedExpression,
    ) -> HirExpr {
        let rhs = self.lower_expression(value);
        if !matches!(target.kind, TypedExpressionKind::This { .. }) {
            return rhs;
        }
        let Some(abstract_ty) = self
            .pos_class
            .and_then(|class| self.symbol_table.get_symbol(class))
            .map(|class| class.type_id)
        else {
            return rhs;
        };
        let boxes = {
            let table = self.type_table.borrow();
            let is_dynamic =
                |ty: TypeId| matches!(table.get(ty).map(|t| &t.kind), Some(TypeKind::Dynamic));
            matches!(
                table.get(abstract_ty).map(|t| &t.kind),
                Some(TypeKind::Abstract { underlying: Some(underlying), .. })
                    if is_dynamic(*underlying)
            ) && !is_dynamic(value.expr_type)
        };
        if !boxes {
            return rhs;
        }
        HirExpr::new(
            HirExprKind::Cast {
                expr: Box::new(rhs),
                target: abstract_ty,
                is_safe: true,
                is_checked: false,
            },
            abstract_ty,
            self.current_lifetime,
            value.source_location,
        )
    }

    fn lower_literal(&mut self, lit: &LiteralValue) -> HirLiteral {
        match lit {
            LiteralValue::Int(i) => HirLiteral::Int(*i),
            LiteralValue::Float(f) => HirLiteral::Float(*f),
            LiteralValue::String(s) => HirLiteral::String(self.intern_str(s)),
            LiteralValue::Bool(b) => HirLiteral::Bool(*b),
            LiteralValue::Char(c) => HirLiteral::String(self.intern_str(&c.to_string())),
            LiteralValue::Regex(pattern) => HirLiteral::Regex {
                pattern: self.intern_str(pattern),
                flags: self.intern_str(""),
            },
            LiteralValue::RegexWithFlags { pattern, flags } => HirLiteral::Regex {
                pattern: self.intern_str(pattern),
                flags: self.intern_str(flags),
            },
        }
    }

    fn convert_unary_op(&self, op: &UnaryOperator) -> HirUnaryOp {
        match op {
            UnaryOperator::Not => HirUnaryOp::Not,
            UnaryOperator::Neg => HirUnaryOp::Neg,
            UnaryOperator::BitNot => HirUnaryOp::BitNot,
            UnaryOperator::PreInc => HirUnaryOp::PreIncr,
            UnaryOperator::PreDec => HirUnaryOp::PreDecr,
            UnaryOperator::PostInc => HirUnaryOp::PostIncr,
            UnaryOperator::PostDec => HirUnaryOp::PostDecr,
        }
    }

    fn convert_binary_op(&self, op: &BinaryOperator) -> HirBinaryOp {
        match op {
            BinaryOperator::Add => HirBinaryOp::Add,
            BinaryOperator::Sub => HirBinaryOp::Sub,
            BinaryOperator::Mul => HirBinaryOp::Mul,
            BinaryOperator::Div => HirBinaryOp::Div,
            BinaryOperator::Mod => HirBinaryOp::Mod,
            BinaryOperator::Eq => HirBinaryOp::Eq,
            BinaryOperator::Ne => HirBinaryOp::Ne,
            BinaryOperator::Lt => HirBinaryOp::Lt,
            BinaryOperator::Le => HirBinaryOp::Le,
            BinaryOperator::Gt => HirBinaryOp::Gt,
            BinaryOperator::Ge => HirBinaryOp::Ge,
            BinaryOperator::And => HirBinaryOp::And,
            BinaryOperator::Or => HirBinaryOp::Or,
            BinaryOperator::BitAnd => HirBinaryOp::BitAnd,
            BinaryOperator::BitOr => HirBinaryOp::BitOr,
            BinaryOperator::BitXor => HirBinaryOp::BitXor,
            BinaryOperator::Shl => HirBinaryOp::Shl,
            BinaryOperator::Shr => HirBinaryOp::Shr,
            BinaryOperator::Ushr => HirBinaryOp::Ushr,
            BinaryOperator::NullCoal => HirBinaryOp::NullCoalesce,
            BinaryOperator::Range => HirBinaryOp::Range,
            _ => HirBinaryOp::Add, // Default fallback
        }
    }

    fn convert_visibility(&self, vis: Visibility) -> HirVisibility {
        match vis {
            Visibility::Public => HirVisibility::Public,
            Visibility::Private => HirVisibility::Private,
            Visibility::Protected => HirVisibility::Protected,
            Visibility::Internal => HirVisibility::Internal,
        }
    }

    fn lower_import(&mut self, import: &TypedImport) {
        // Convert module path from InternedString to String
        let module_path_str = self
            .string_interner
            .get(import.module_path)
            .unwrap_or("Unknown");
        let module_path = module_path_str.split('.').map(|s| s.to_string()).collect();

        // Convert imported symbols from InternedString to SymbolId
        // For now, we just track the symbol names - actual symbol resolution happens during import
        let imported_symbols = if let Some(symbols) = &import.imported_symbols {
            // Create symbol IDs for each imported symbol name
            symbols
                .iter()
                .filter_map(|&sym_str| {
                    // Look up the symbol in the symbol table
                    // The symbol should have been registered during TAST lowering
                    // if let Some(name) = self.string_interner.get(sym_str) {
                    //     debug!(": Lowering import symbol: {}", name);
                    // }
                    None // For now, we don't track the actual SymbolIds in HIR imports
                })
                .collect()
        } else {
            Vec::new()
        };

        // Convert alias if present
        let alias = import
            .alias
            .and_then(|a| self.string_interner.get(a).map(|s| s.to_string()));

        let hir_import = HirImport {
            module_path,
            imported_symbols,
            alias,
            is_static_extension: false, // TODO: detect 'using' imports
        };

        self.module.imports.push(hir_import);
    }

    /// A module-level var/final is a global initialized with the module.
    fn lower_module_field(&mut self, field: &TypedModuleField) {
        let (ty, init, is_const) = match &field.kind {
            TypedModuleFieldKind::Var {
                field_type,
                initializer,
                ..
            } => (*field_type, initializer, false),
            TypedModuleFieldKind::Final {
                field_type,
                initializer,
            } => (*field_type, initializer, true),
            TypedModuleFieldKind::Function(_) => return,
        };
        let init = init.as_ref().map(|e| self.lower_expression(e));
        self.module.globals.insert(
            field.symbol_id,
            HirGlobal {
                symbol_id: field.symbol_id,
                ty,
                init,
                is_const,
            },
        );
    }

    fn lower_type_params(&mut self, params: &[TypedTypeParameter]) -> Vec<HirTypeParam> {
        params
            .iter()
            .map(|param| HirTypeParam {
                name: param.name.clone(),
                bounds: param.constraints.clone(),
                default: param.default_type,
            })
            .collect()
    }

    /// `if (p == null) p = default;` for each String or `Null<scalar>`
    /// parameter with a non-null default: Haxe applies a default in the
    /// callee, so an explicit null or a call through a function value still
    /// gets it. A plain Int is defaulted by MIR, which takes it as a
    /// `NullInt` (`bind_defaulted_int_param`); a Float or Bool has no null.
    fn param_default_guards(&mut self, params: &[TypedParameter]) -> Vec<HirStatement> {
        let mut guards = Vec::new();
        for param in params {
            let Some(default) = &param.default_value else {
                continue;
            };
            let (is_string, nullable_scalar, is_float) = {
                let tt = self.type_table.borrow();
                let mut ty = param.param_type;
                let mut nullable = false;
                for _ in 0..8 {
                    match tt.get(ty).map(|t| &t.kind) {
                        Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                        Some(TypeKind::Optional { inner_type }) => {
                            nullable = true;
                            ty = *inner_type;
                        }
                        _ => break,
                    }
                }
                let kind = tt.get(ty).map(|t| &t.kind);
                (
                    matches!(kind, Some(TypeKind::String)),
                    nullable
                        && matches!(kind, Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool)),
                    matches!(kind, Some(TypeKind::Float)),
                )
            };
            if !(is_string || nullable_scalar) || matches!(default.kind, TypedExpressionKind::Null)
            {
                continue;
            }
            let location = param.source_location;
            let value = HirExpr::new(
                HirExprKind::Variable {
                    symbol: param.symbol_id,
                    capture_mode: None,
                },
                param.param_type,
                self.current_lifetime,
                location,
            );
            let condition = HirExpr::new(
                HirExprKind::Binary {
                    op: HirBinaryOp::Eq,
                    lhs: Box::new(value),
                    rhs: Box::new(self.make_null_literal()),
                },
                self.get_bool_type(),
                self.current_lifetime,
                location,
            );
            // `?y:Null<Float> = 6` stores a Float, not an Int box.
            let rhs = match &default.kind {
                TypedExpressionKind::Literal {
                    value: LiteralValue::Int(n),
                } if is_float => HirExpr::new(
                    HirExprKind::Literal(HirLiteral::Float(*n as f64)),
                    self.type_table.borrow().float_type(),
                    self.current_lifetime,
                    default.source_location,
                ),
                _ => self.lower_expression(default),
            };
            let assign = HirStatement::Assign {
                lhs: HirLValue::Variable(param.symbol_id),
                rhs,
                op: None,
            };
            guards.push(HirStatement::If {
                condition,
                then_branch: HirBlock::new(vec![assign], self.current_scope),
                else_branch: None,
            });
        }
        guards
    }

    fn lower_param(&mut self, param: &TypedParameter) -> HirParam {
        HirParam {
            symbol_id: param.symbol_id, // Preserve symbol ID for variable lookup in MIR!
            name: param.name.clone(),
            ty: param.param_type,
            default: param
                .default_value
                .as_ref()
                .map(|e| self.lower_expression(e)),
            is_optional: param.is_optional,
            is_rest: false, // TODO: Extract from parameter metadata
            ownership: param.ownership,
        }
    }

    fn lower_metadata(&mut self, _metadata: &[TypedMetadata]) -> Vec<HirAttribute> {
        // TODO: Implement metadata lowering
        Vec::new()
    }

    /// At a method-call boundary, when the receiver is `Array<Interface>`
    /// (or any generic container whose first type arg is an interface) and
    /// the arg is a Class implementing that interface, wrap the arg in a
    /// `HirExprKind::Cast`. MIR's Cast handler then emits the fat-pointer
    /// wrap, so subsequent dispatches via the stored interface value work
    /// instead of segfaulting on a raw class pointer.
    ///
    /// Looking up the method's signature directly fails for stdlib methods
    /// (their type_id is invalid). Instead we drive the coercion from the
    /// receiver's container element type — sufficient for `push`,
    /// `unshift`, `set`, etc., where the parameter is `T`.
    fn maybe_promote_class_arg_to_interface(
        &mut self,
        arg: HirExpr,
        receiver_type: TypeId,
        method_symbol: SymbolId,
        param_index: usize,
        source_location: SourceLocation,
    ) -> HirExpr {
        // Determine the target interface type for this argument slot.
        //
        //   (a) Container receivers (Array<I>, generic first-arg): the element
        //       type — covers `push`/`unshift`/`set` where the param is `T`.
        //   (b) Plain methods `m(p:I)`: the method symbol's Function-type
        //       parameter at `param_index`. This is the case a plain
        //       `register(name, builder:Builder)` needs — WITHOUT it the class
        //       arg is passed as a raw pointer and later interface dispatch
        //       reads past the object → SIGSEGV (cross-module especially,
        //       where the call-site fat-ptr wrap has no param-iface info).
        let method_ty = self
            .symbol_table
            .get_symbol(method_symbol)
            .map(|s| s.type_id);
        let target_iface_type = {
            let type_table = self.type_table.borrow();
            let from_container = match type_table.get(receiver_type).map(|t| &t.kind) {
                Some(crate::tast::TypeKind::Array { element_type }) => Some(*element_type),
                Some(crate::tast::TypeKind::GenericInstance { type_args, .. })
                    if !type_args.is_empty() =>
                {
                    Some(type_args[0])
                }
                _ => None,
            };
            from_container.or_else(|| {
                // Method Function-type params. `param_index` is the ORIGINAL
                // argument index (0-based, receiver excluded), which matches
                // the declared parameter list.
                method_ty.and_then(|mt| match type_table.get(mt).map(|t| &t.kind) {
                    Some(crate::tast::TypeKind::Function { params, .. }) => {
                        params.get(param_index).copied()
                    }
                    _ => None,
                })
            })
        };
        let Some(target_iface_type) = target_iface_type else {
            return arg;
        };

        self.coerce_parameter_argument(arg, target_iface_type, source_location, false)
    }

    /// The interface a cast from `source` to `target` upcasts to: `target`
    /// itself, or the interface an abstract `target` wraps.
    fn interface_upcast_target(&self, source: TypeId, target: TypeId) -> Option<TypeId> {
        let underlying_of = |ty: TypeId| match self.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Abstract {
                underlying,
                symbol_id,
                ..
            }) => Some((*underlying, *symbol_id)),
            _ => None,
        };
        // An instance may carry no underlying type; its declaration does.
        let underlying = underlying_of(target).and_then(|(underlying, symbol)| {
            underlying.or_else(|| {
                let declared = self.symbol_table.get_symbol(symbol)?.type_id;
                underlying_of(declared)?.0
            })
        });
        [Some(target), underlying]
            .into_iter()
            .flatten()
            .find(|&t| self.class_implements_interface(source, t))
    }

    /// `source` is a class type whose hierarchy includes the interface `target`.
    /// Supertypes are compared by symbol, so `IG<Int>` matches a declared `IG<T>`.
    fn class_implements_interface(&self, source: TypeId, target: TypeId) -> bool {
        let type_table = self.type_table.borrow();
        let nominal = |mut ty: TypeId| {
            for _ in 0..8 {
                match type_table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Class { symbol_id, .. }) => return Some((*symbol_id, false)),
                    Some(TypeKind::Interface { symbol_id, .. }) => return Some((*symbol_id, true)),
                    Some(TypeKind::GenericInstance { base_type, .. }) => ty = *base_type,
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => return None,
                }
            }
            None
        };
        let (Some((class, false)), Some((iface, true))) = (nominal(source), nominal(target)) else {
            return false;
        };
        let mut queue = vec![class];
        let mut seen = std::collections::BTreeSet::new();
        while let Some(sym) = queue.pop() {
            if !seen.insert(sym) {
                continue;
            }
            let Some(hierarchy) = self.symbol_table.get_class_hierarchy(sym) else {
                continue;
            };
            for &sup in hierarchy.superclass.iter().chain(&hierarchy.interfaces) {
                match nominal(sup) {
                    Some((s, true)) if s == iface => return true,
                    Some((s, _)) => queue.push(s),
                    None => {}
                }
            }
        }
        false
    }

    /// Preserve representation changes when a formal parameter is substituted.
    fn coerce_parameter_argument(
        &mut self,
        mut arg: HirExpr,
        target_type: TypeId,
        source_location: SourceLocation,
        include_structural: bool,
    ) -> HirExpr {
        let (target_iface_type, source_type) = {
            let table = self.type_table.borrow();
            let resolve = |mut ty| {
                for _ in 0..table.len() {
                    match table.get(ty).map(|t| &t.kind) {
                        Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                        _ => break,
                    }
                }
                ty
            };
            (resolve(target_type), resolve(arg.ty))
        };
        let (target_needs_wrapper, arg_is_class) = {
            let type_table = self.type_table.borrow();
            let target_kind = type_table.get(target_iface_type).map(|t| &t.kind);
            let target_needs_wrapper = matches!(target_kind, Some(TypeKind::Interface { .. }))
                || (include_structural && matches!(target_kind, Some(TypeKind::Anonymous { .. })));
            let arg_class = matches!(
                type_table.get(source_type).map(|t| &t.kind),
                Some(crate::tast::TypeKind::Class { .. })
            );
            (target_needs_wrapper, arg_class)
        };
        let abstract_conversion = {
            let table = self.type_table.borrow();
            matches!(
                table.get(source_type).map(|t| &t.kind),
                Some(TypeKind::Abstract { .. })
            ) && table.get(source_type).map(|t| &t.kind)
                != table.get(target_iface_type).map(|t| &t.kind)
                && !matches!(
                    table.get(target_iface_type).map(|t| &t.kind),
                    None | Some(
                        TypeKind::Dynamic
                            | TypeKind::Optional { .. }
                            | TypeKind::TypeParameter { .. }
                            | TypeKind::Unknown
                    )
                )
        };
        if abstract_conversion {
            return HirExpr::new(
                HirExprKind::Cast {
                    expr: Box::new(arg),
                    target: target_iface_type,
                    is_safe: true,
                    is_checked: false,
                },
                target_iface_type,
                self.current_lifetime,
                source_location,
            );
        }
        if !target_needs_wrapper || !arg_is_class {
            return arg;
        }

        arg.ty = source_type;
        // Keep the concrete source type inside the cast so MIR can build
        // the interface or structural representation required by the parameter.
        HirExpr::new(
            HirExprKind::Cast {
                expr: Box::new(arg),
                target: target_iface_type,
                is_safe: true,
                is_checked: false,
            },
            target_iface_type,
            self.current_lifetime,
            source_location,
        )
    }

    /// Desugar array comprehension into a loop that builds an array
    /// [for (x in xs) if (condition) expression] becomes:
    /// {
    ///     let result = [];
    ///     let idx = 0;
    ///     for (x in xs) {
    ///         if (condition) {
    ///             result[idx] = expression;
    ///             idx += 1;
    ///         }
    ///     }
    ///     result
    /// }
    fn desugar_array_comprehension(
        &mut self,
        for_parts: &[TypedComprehensionFor],
        expression: &TypedExpression,
        element_type: TypeId,
    ) -> HirExprKind {
        // Full desugaring: [for (x in xs) if (cond) expr] becomes:
        // {
        //     let _tmp = [];
        //     let _idx = 0;
        //     for (x in xs) {
        //         if (cond) {
        //             _tmp[_idx] = expr;
        //             _idx += 1;
        //         }
        //     }
        //     _tmp
        // }

        let mut statements = Vec::new();

        // 1. Create temporary array variable
        let (temp_name, temp_symbol) = self.gen_temp_var();
        let array_type = self.type_table.borrow_mut().create_array_type(element_type);

        // Create empty array literal
        let empty_array = HirExpr::new(
            HirExprKind::Array {
                elements: Vec::new(),
            },
            array_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );

        // let _tmp = []
        statements.push(HirStatement::Let {
            pattern: HirPattern::Variable {
                name: temp_name.clone(),
                symbol: temp_symbol,
            },
            type_hint: Some(array_type),
            init: Some(empty_array),
            is_mutable: true,
        });

        // 1b. Create temporary array write index
        let (index_name, index_symbol) = self.gen_temp_var();
        let int_type = self.get_int_type();
        let zero = HirExpr::new(
            HirExprKind::Literal(HirLiteral::Int(0)),
            int_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );
        statements.push(HirStatement::Let {
            pattern: HirPattern::Variable {
                name: index_name,
                symbol: index_symbol,
            },
            type_hint: Some(int_type),
            init: Some(zero),
            is_mutable: true,
        });

        // 2. Build nested for loops
        let mut current_body = match self.build_comprehension_body(
            expression,
            temp_symbol,
            index_symbol,
            array_type,
            int_type,
        ) {
            Ok(body) => body,
            Err(err) => {
                // If we can't build the comprehension body, return an error expression
                let error_expr = self.make_error_expr(&err, SourceLocation::unknown());
                return error_expr.kind;
            }
        };

        // Iterate through for parts in reverse to build nested structure
        for for_part in for_parts.iter().rev() {
            let pattern = if let Some(key_var) = for_part.key_var_symbol {
                // Key-value iteration
                HirPattern::Tuple(vec![
                    HirPattern::Variable {
                        name: self.get_symbol_name(key_var),
                        symbol: key_var,
                    },
                    HirPattern::Variable {
                        name: self.get_symbol_name(for_part.var_symbol),
                        symbol: for_part.var_symbol,
                    },
                ])
            } else {
                // Simple iteration
                HirPattern::Variable {
                    name: self.get_symbol_name(for_part.var_symbol),
                    symbol: for_part.var_symbol,
                }
            };

            // Create for-in loop
            let iterator = self.lower_expression(&for_part.iterator);
            let for_stmt = self
                .inline_abstract_for_in(&pattern, &for_part.iterator, current_body.clone())
                .unwrap_or(HirStatement::ForIn {
                    label: None,
                    pattern,
                    iterator,
                    body: current_body,
                });

            current_body = HirBlock::new(vec![for_stmt], self.current_scope);
        }

        // Add the nested loops to statements
        statements.extend(current_body.statements);

        // 3. Return the temporary array variable
        let result_expr = HirExpr::new(
            HirExprKind::Variable {
                symbol: temp_symbol,
                capture_mode: None,
            },
            array_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );

        // Create block that evaluates to the array
        let block = HirBlock {
            statements,
            expr: Some(Box::new(result_expr)),
            scope: self.current_scope,
        };

        HirExprKind::Block(block)
    }

    /// Desugar `[for (x in xs) k => v]` the way the array form is desugared,
    /// except the accumulator is a map and each step is `_tmp[k] = v` -- a map
    /// is index-assigned exactly like an array, so no counter is needed.
    fn desugar_map_comprehension(
        &mut self,
        for_parts: &[TypedComprehensionFor],
        key_expr: &TypedExpression,
        value_expr: &TypedExpression,
        map_type: TypeId,
    ) -> HirExprKind {
        let mut statements = Vec::new();

        let (temp_name, temp_symbol) = self.gen_temp_var();
        let empty_map = HirExpr::new(
            HirExprKind::Map {
                entries: Vec::new(),
            },
            map_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );
        statements.push(HirStatement::Let {
            pattern: HirPattern::Variable {
                name: temp_name,
                symbol: temp_symbol,
            },
            type_hint: Some(map_type),
            init: Some(empty_map),
            is_mutable: true,
        });

        let map_ref = |this: &Self| {
            HirExpr::new(
                HirExprKind::Variable {
                    symbol: temp_symbol,
                    capture_mode: None,
                },
                map_type,
                this.current_lifetime,
                SourceLocation::unknown(),
            )
        };

        let mut key = key_expr;
        let mut filters = Vec::new();
        while let TypedExpressionKind::Conditional {
            condition,
            then_expr,
            else_expr: None,
        } = &key.kind
        {
            filters.push(condition.as_ref());
            key = then_expr;
        }
        let set_entry = HirStatement::Assign {
            lhs: HirLValue::Index {
                object: Box::new(map_ref(self)),
                index: Box::new(self.lower_expression(key)),
            },
            rhs: self.lower_expression(value_expr),
            op: None,
        };
        let mut current_body = HirBlock::new(vec![set_entry], self.current_scope);
        for filter in filters.into_iter().rev() {
            current_body = HirBlock::new(
                vec![HirStatement::If {
                    condition: self.lower_expression(filter),
                    then_branch: current_body,
                    else_branch: None,
                }],
                self.current_scope,
            );
        }

        for for_part in for_parts.iter().rev() {
            let pattern = if let Some(key_var) = for_part.key_var_symbol {
                HirPattern::Tuple(vec![
                    HirPattern::Variable {
                        name: self.get_symbol_name(key_var),
                        symbol: key_var,
                    },
                    HirPattern::Variable {
                        name: self.get_symbol_name(for_part.var_symbol),
                        symbol: for_part.var_symbol,
                    },
                ])
            } else {
                HirPattern::Variable {
                    name: self.get_symbol_name(for_part.var_symbol),
                    symbol: for_part.var_symbol,
                }
            };
            let for_stmt = HirStatement::ForIn {
                label: None,
                pattern,
                iterator: self.lower_expression(&for_part.iterator),
                body: current_body,
            };
            current_body = HirBlock::new(vec![for_stmt], self.current_scope);
        }
        statements.extend(current_body.statements);

        HirExprKind::Block(HirBlock {
            statements,
            expr: Some(Box::new(map_ref(self))),
            scope: self.current_scope,
        })
    }

    /// Build the innermost body for array comprehension that pushes to the array.
    /// Handles filtered comprehensions: `[for (x in xs) if (cond) expr]` desugars to
    /// `if (cond) { _tmp.push(expr); }` instead of `_tmp.push(if (cond) expr else default)`.
    fn build_comprehension_body(
        &mut self,
        expression: &TypedExpression,
        array_symbol: SymbolId,
        index_symbol: SymbolId,
        array_type: TypeId,
        int_type: TypeId,
    ) -> Result<HirBlock, String> {
        // The body is rewritten the way Haxe does it: the push moves into
        // every branch of an `if` and onto the trailing expression of a block,
        // so an iteration that reaches no value (an `if` without `else`)
        // contributes no element.
        match &expression.kind {
            TypedExpressionKind::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                let then_branch = self.build_comprehension_body(
                    then_expr,
                    array_symbol,
                    index_symbol,
                    array_type,
                    int_type,
                )?;
                let else_branch = match else_expr {
                    Some(else_expr) => Some(self.build_comprehension_body(
                        else_expr,
                        array_symbol,
                        index_symbol,
                        array_type,
                        int_type,
                    )?),
                    None => None,
                };
                let if_stmt = HirStatement::If {
                    condition: self.lower_expression(condition),
                    then_branch,
                    else_branch,
                };
                return Ok(HirBlock::new(vec![if_stmt], self.current_scope));
            }
            TypedExpressionKind::Block { statements, .. } => {
                if let Some((
                    TypedStatement::Expression {
                        expression: tail, ..
                    },
                    leading,
                )) = statements.split_last()
                {
                    let mut stmts: Vec<HirStatement> =
                        leading.iter().map(|s| self.lower_statement(s)).collect();
                    let tail_block = self.build_comprehension_body(
                        tail,
                        array_symbol,
                        index_symbol,
                        array_type,
                        int_type,
                    )?;
                    stmts.extend(tail_block.statements);
                    return Ok(HirBlock::new(stmts, self.current_scope));
                }
            }
            _ => {}
        }

        self.build_comprehension_push(expression, array_symbol, index_symbol, array_type, int_type)
    }

    /// Emit `_tmp[_idx] = expression; _idx += 1` as an HIR block.
    fn build_comprehension_push(
        &mut self,
        expression: &TypedExpression,
        array_symbol: SymbolId,
        index_symbol: SymbolId,
        array_type: TypeId,
        int_type: TypeId,
    ) -> Result<HirBlock, String> {
        let array_ref = HirExpr::new(
            HirExprKind::Variable {
                symbol: array_symbol,
                capture_mode: None,
            },
            array_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );

        let index_ref = HirExpr::new(
            HirExprKind::Variable {
                symbol: index_symbol,
                capture_mode: None,
            },
            int_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );

        let assign_into_array = HirStatement::Assign {
            lhs: HirLValue::Index {
                object: Box::new(array_ref),
                index: Box::new(index_ref),
            },
            rhs: self.lower_expression(expression),
            op: None,
        };

        let one = HirExpr::new(
            HirExprKind::Literal(HirLiteral::Int(1)),
            int_type,
            self.current_lifetime,
            SourceLocation::unknown(),
        );
        let increment_index = HirStatement::Assign {
            lhs: HirLValue::Variable(index_symbol),
            rhs: one,
            op: Some(HirBinaryOp::Add),
        };

        Ok(HirBlock::new(
            vec![assign_into_array, increment_index],
            self.current_scope,
        ))
    }

    fn make_bool_literal(&self, value: bool) -> HirExpr {
        HirExpr::new(
            HirExprKind::Literal(HirLiteral::Bool(value)),
            self.get_bool_type(),
            self.current_lifetime,
            SourceLocation::unknown(),
        )
    }

    fn make_null_literal(&self) -> HirExpr {
        HirExpr::new(
            HirExprKind::Null,
            self.get_null_type(),
            self.current_lifetime,
            SourceLocation::unknown(),
        )
    }

    /// Lower a case body into an `HirBlock` whose effect is to assign
    /// the case's "value" to `result_symbol` (the switch-as-expression
    /// temp). Two shapes:
    ///
    /// - `case X: <expr>;` — the body is a single `Expression`
    ///   statement; lower the expression and emit `result = expr`.
    /// - `case X: <stmt>; ...; <expr>;` — the body is a `Block`. Lower
    ///   every leading statement as-is, then turn the trailing
    ///   expression (if present) into the assignment. Without this
    ///   split, the trailing expression of a multi-statement case
    ///   body would be buried inside a `HirStatement::Expression`
    ///   and the switch's result temp would keep its default value
    ///   (manifests as the case body running to completion but the
    ///   post-switch read getting the wrong value, often SIGILLs
    ///   downstream).
    /// - Anything else — lower as a single statement with no
    ///   assignment; result keeps its default (rare).
    fn lower_case_body_to_assign(
        &mut self,
        body: &TypedStatement,
        result_symbol: SymbolId,
    ) -> HirBlock {
        // Multi-statement case bodies (e.g. `case 14: var x = …; x * 2;`)
        // arrive from the parser as `Expression { Block { statements } }`,
        // not as a `TypedStatement::Block` directly. Unwrap that shape
        // so the trailing expression can be hoisted into the
        // result-temp assignment.
        if let TypedStatement::Expression { expression, .. } = body {
            if let TypedExpressionKind::Block { statements, .. } = &expression.kind {
                return self.lower_block_stmts_to_assign(statements, result_symbol);
            }
        }
        match body {
            TypedStatement::Expression { expression, .. } => {
                let case_expr = self.lower_expression(expression);
                let assign = HirStatement::Assign {
                    lhs: HirLValue::Variable(result_symbol),
                    rhs: case_expr,
                    op: None,
                };
                HirBlock {
                    statements: vec![assign],
                    expr: None,
                    scope: self.current_scope,
                }
            }
            TypedStatement::Block { statements, .. } => {
                self.lower_block_stmts_to_assign(statements, result_symbol)
            }
            _ => HirBlock {
                statements: vec![self.lower_statement(body)],
                expr: None,
                scope: self.current_scope,
            },
        }
    }

    /// Shared body: take a slice of `TypedStatement`s, split off the
    /// trailing `Expression` (if any), lower the leading statements
    /// in order, then append `result_symbol = trailing_expr`. Used
    /// by both the direct `TypedStatement::Block` arm and the
    /// `Expression { Block { … } }` shape that comes out of the
    /// parser for multi-statement case bodies.
    fn lower_block_stmts_to_assign(
        &mut self,
        statements: &[TypedStatement],
        result_symbol: SymbolId,
    ) -> HirBlock {
        let mut leading = statements[..Self::live_len(statements)].to_vec();
        let trailing_expr = match leading.last() {
            Some(TypedStatement::Expression { expression, .. }) => {
                let e = expression.clone();
                leading.pop();
                Some(e)
            }
            _ => None,
        };
        let mut hir_stmts: Vec<HirStatement> =
            leading.iter().map(|s| self.lower_statement(s)).collect();
        if let Some(tail) = trailing_expr {
            let case_expr = self.lower_expression(&tail);
            hir_stmts.push(HirStatement::Assign {
                lhs: HirLValue::Variable(result_symbol),
                rhs: case_expr,
                op: None,
            });
        }
        HirBlock {
            statements: hir_stmts,
            expr: None,
            scope: self.current_scope,
        }
    }

    /// Lower a case body into a value-producing `HirExpr` for the
    /// if-else-chain lowering of switch-as-expression with literal
    /// patterns. Mirrors `lower_case_body_to_assign` but produces an
    /// `HirExpr` (the chain's branch value) rather than emitting an
    /// assignment statement.
    fn lower_case_body_to_expr(
        &mut self,
        body: &TypedStatement,
        result_ty: crate::tast::TypeId,
    ) -> HirExpr {
        // Same unwrap as the assign variant: multi-statement case
        // bodies are `Expression { Block { … } }` — drill in so the
        // block's trailing expression becomes the produced value
        // instead of being buried as an inner `Expression` statement
        // with no escape.
        if let TypedStatement::Expression { expression, .. } = body {
            if let TypedExpressionKind::Block { statements, .. } = &expression.kind {
                return self.lower_block_stmts_to_expr(statements, result_ty);
            }
        }
        match body {
            TypedStatement::Expression { expression, .. } => self.lower_expression(expression),
            TypedStatement::Block { statements, .. } => {
                self.lower_block_stmts_to_expr(statements, result_ty)
            }
            _ => {
                let block = HirBlock {
                    statements: vec![self.lower_statement(body)],
                    expr: None,
                    scope: self.current_scope,
                };
                HirExpr::new(
                    HirExprKind::Block(block),
                    result_ty,
                    self.current_lifetime,
                    SourceLocation::unknown(),
                )
            }
        }
    }

    /// Shared body for `lower_case_body_to_expr`. Returns an
    /// `HirExpr::Block` whose trailing expression IS the case's value.
    fn lower_block_stmts_to_expr(
        &mut self,
        statements: &[TypedStatement],
        result_ty: crate::tast::TypeId,
    ) -> HirExpr {
        let mut leading = statements[..Self::live_len(statements)].to_vec();
        let trailing_expr = match leading.last() {
            Some(TypedStatement::Expression { expression, .. }) => {
                let e = expression.clone();
                leading.pop();
                Some(e)
            }
            _ => None,
        };
        let hir_stmts: Vec<HirStatement> =
            leading.iter().map(|s| self.lower_statement(s)).collect();
        let trailing_hir = trailing_expr.map(|e| Box::new(self.lower_expression(&e)));
        let block = HirBlock {
            statements: hir_stmts,
            expr: trailing_hir,
            scope: self.current_scope,
        };
        HirExpr::new(
            HirExprKind::Block(block),
            result_ty,
            self.current_lifetime,
            SourceLocation::unknown(),
        )
    }

    fn add_error(&mut self, msg: &str, location: SourceLocation) {
        self.errors.push(LoweringError {
            message: msg.to_string(),
            location,
        });
    }

    /// Create an error expression node that preserves structure during error recovery
    /// Get a human-readable name for an expression type
    fn get_expression_type_name(&self, kind: &TypedExpressionKind) -> String {
        match kind {
            TypedExpressionKind::Literal { .. } => "literal expression".to_string(),
            TypedExpressionKind::Variable { .. } => "variable reference".to_string(),
            TypedExpressionKind::This { .. } => "'this' reference".to_string(),
            TypedExpressionKind::Super { .. } => "'super' reference".to_string(),
            TypedExpressionKind::Null => "null literal".to_string(),
            TypedExpressionKind::FieldAccess { .. } => "field access".to_string(),
            TypedExpressionKind::ArrayAccess { .. } => "array access".to_string(),
            TypedExpressionKind::FunctionCall { .. } => "function call".to_string(),
            TypedExpressionKind::MethodCall { .. } => "method call".to_string(),
            TypedExpressionKind::StaticMethodCall { .. } => "static method call".to_string(),
            TypedExpressionKind::New { .. } => "object construction (new)".to_string(),
            TypedExpressionKind::UnaryOp { .. } => "unary operation".to_string(),
            TypedExpressionKind::BinaryOp { .. } => "binary operation".to_string(),
            TypedExpressionKind::Cast { .. } => "type cast".to_string(),
            TypedExpressionKind::Conditional { .. } => {
                "conditional expression (ternary)".to_string()
            }
            TypedExpressionKind::FunctionLiteral { .. } => "function literal".to_string(),
            TypedExpressionKind::ArrayLiteral { .. } => "array literal".to_string(),
            TypedExpressionKind::ObjectLiteral { .. } => "object literal".to_string(),
            TypedExpressionKind::MapLiteral { .. } => "map literal".to_string(),
            TypedExpressionKind::Block { .. } => "block expression".to_string(),
            TypedExpressionKind::StringInterpolation { .. } => "string interpolation".to_string(),
            TypedExpressionKind::ArrayComprehension { .. } => "array comprehension".to_string(),
            TypedExpressionKind::Return { .. } => "return statement".to_string(),
            TypedExpressionKind::Break => "break statement".to_string(),
            TypedExpressionKind::Continue => "continue statement".to_string(),
            TypedExpressionKind::Switch { .. } => "switch expression".to_string(),
            TypedExpressionKind::Throw { .. } => "throw expression".to_string(),
            TypedExpressionKind::Try { .. } => "try-catch expression".to_string(),
            TypedExpressionKind::VarDeclarationExpr { .. } => "variable declaration".to_string(),
            TypedExpressionKind::FinalDeclarationExpr { .. } => "final declaration".to_string(),
            other => {
                let debug = format!("{:?}", other);
                let variant = debug
                    .split(|c: char| !c.is_alphanumeric())
                    .next()
                    .unwrap_or("");
                format!("unsupported expression type {}", variant)
            }
        }
    }

    fn make_error_expr(&mut self, msg: &str, location: SourceLocation) -> HirExpr {
        self.add_error(msg, location);
        HirExpr::new(
            // Use Untyped as a placeholder for error expressions
            HirExprKind::Untyped(Box::new(HirExpr::new(
                HirExprKind::Null,
                self.get_dynamic_type(),
                self.current_lifetime,
                location,
            ))),
            self.get_dynamic_type(),
            self.current_lifetime,
            location,
        )
    }

    /// Create an error statement node
    fn make_error_stmt(&mut self, msg: &str, location: SourceLocation) -> HirStatement {
        self.add_error(msg, location);
        // Return a no-op statement
        HirStatement::Expr(self.make_error_expr(msg, location))
    }

    /// Get symbol name from symbol table
    fn get_symbol_name(&self, symbol_id: SymbolId) -> InternedString {
        // Look up symbol name from the symbol table
        if let Some(symbol_info) = self.symbol_table.get_symbol(symbol_id) {
            symbol_info.name
        } else {
            // Fallback for invalid symbols
            let name = format!("unknown_sym_{}", symbol_id.as_raw());
            self.intern_str(&name)
        }
    }

    /// Intern a string
    fn intern_str(&self, s: &str) -> InternedString {
        self.string_interner.intern(s)
    }

    /// Generate a unique temporary variable name
    /// An enum constructor with arguments used as a value is the function
    /// `(a, ..) -> Ctor(a, ..)`.
    fn enum_constructor_value(
        &mut self,
        symbol: SymbolId,
        expr: &TypedExpression,
    ) -> Option<HirExpr> {
        let variant = self.symbol_table.get_symbol(symbol)?;
        if variant.kind != crate::tast::symbols::SymbolKind::EnumVariant {
            return None;
        }
        // The variant's own signature: under an expected enum type the
        // reference itself may be typed as the enum.
        let fn_type = variant.type_id;
        let (params, return_type) = match self.type_table.borrow().get(fn_type)?.kind {
            crate::tast::TypeKind::Function {
                ref params,
                return_type,
                ..
            } if !params.is_empty() => (params.clone(), return_type),
            _ => return None,
        };
        let loc = expr.source_location;
        let lifetime = LifetimeId::first();
        let mut hir_params = Vec::with_capacity(params.len());
        let mut args = Vec::with_capacity(params.len());
        for ty in params {
            let (name, param_symbol) = self.gen_temp_var();
            hir_params.push(HirParam {
                symbol_id: param_symbol,
                name,
                ty,
                default: None,
                is_optional: false,
                is_rest: false,
                ownership: Default::default(),
            });
            args.push(HirExpr::new(
                HirExprKind::Variable {
                    symbol: param_symbol,
                    capture_mode: None,
                },
                ty,
                lifetime,
                loc,
            ));
        }
        let callee = HirExpr::new(
            HirExprKind::Variable {
                symbol,
                capture_mode: None,
            },
            fn_type,
            lifetime,
            loc,
        );
        let body = HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                type_args: Vec::new(),
                args,
                is_method: false,
                target: CallTarget::Function,
            },
            return_type,
            lifetime,
            loc,
        );
        Some(HirExpr::new(
            HirExprKind::Lambda {
                params: hir_params,
                body: Box::new(body),
                captures: Vec::new(),
            },
            fn_type,
            lifetime,
            loc,
        ))
    }

    fn gen_temp_var(&mut self) -> (InternedString, SymbolId) {
        let name = format!("_tmp{}", self.temp_var_counter);
        self.temp_var_counter += 1;
        let interned = self.intern_str(&name);
        // Create a synthetic symbol ID for the temporary
        let symbol_id = SymbolId::from_raw(u32::MAX - self.temp_var_counter);
        (interned, symbol_id)
    }

    /// Desugar pattern matching statement to if-else chain
    fn desugar_pattern_match(
        &mut self,
        value: &TypedExpression,
        patterns: &[TypedPatternCase],
        source_location: SourceLocation,
    ) -> HirStatement {
        if patterns.is_empty() {
            return self.make_error_stmt("Pattern match with no cases", source_location);
        }

        // Generate temp variable to hold matched value
        let (match_var_name, match_var_symbol) = self.gen_temp_var();

        // Create let statement for matched value
        let match_let = HirStatement::Let {
            pattern: HirPattern::Variable {
                name: match_var_name.clone(),
                symbol: match_var_symbol,
            },
            type_hint: Some(value.expr_type),
            init: Some(self.lower_expression(value)),
            is_mutable: false,
        };

        // Build if-else chain from patterns
        let mut else_branch: Option<HirBlock> = None;

        // Process patterns in reverse to build nested if-else
        for (i, case) in patterns.iter().enumerate().rev() {
            let is_last = i == patterns.len() - 1;

            // Generate condition from pattern
            let (condition, bindings) =
                self.pattern_to_condition(&case.pattern, match_var_symbol, value.expr_type);

            // Add guard condition if present
            let final_condition = if let Some(guard) = &case.guard {
                // Combine pattern condition with guard: pattern_cond && guard
                HirExpr::new(
                    HirExprKind::Binary {
                        op: HirBinaryOp::And,
                        lhs: Box::new(condition),
                        rhs: Box::new(self.lower_expression(guard)),
                    },
                    self.get_bool_type(),
                    self.current_lifetime,
                    source_location,
                )
            } else {
                condition
            };

            // Build body with bindings
            let mut body_stmts = Vec::new();

            // Add variable bindings from pattern
            for (bind_symbol, bind_expr) in bindings {
                body_stmts.push(HirStatement::Let {
                    pattern: HirPattern::Variable {
                        name: self.get_symbol_name(bind_symbol),
                        symbol: bind_symbol,
                    },
                    type_hint: None, // Let type inference handle it
                    init: Some(bind_expr),
                    is_mutable: false,
                });
            }

            // Add the actual case body
            body_stmts.push(self.lower_statement(&case.body));

            let then_branch = HirBlock::new(body_stmts, self.current_scope);

            // Create if statement
            let if_stmt = HirStatement::If {
                condition: final_condition,
                then_branch,
                else_branch,
            };

            // This if becomes the else branch for the previous case
            else_branch = Some(HirBlock::new(vec![if_stmt], self.current_scope));
        }

        // Combine match variable declaration with the if-else chain
        let mut statements = vec![match_let];
        if let Some(else_block) = else_branch {
            // The else_block contains the entire if-else chain
            statements.extend(else_block.statements);
        }

        // Wrap in a block statement
        HirStatement::Expr(HirExpr::new(
            HirExprKind::Block(HirBlock::new(statements, self.current_scope)),
            self.get_void_type(),
            self.current_lifetime,
            source_location,
        ))
    }

    /// Convert a pattern to a condition expression and extract variable bindings
    fn pattern_to_condition(
        &mut self,
        pattern: &TypedPattern,
        match_var: SymbolId,
        match_type: TypeId,
    ) -> (HirExpr, Vec<(SymbolId, HirExpr)>) {
        let mut bindings = Vec::new();

        let condition = match pattern {
            TypedPattern::Wildcard { .. } => {
                // Wildcard always matches
                self.make_bool_literal(true)
            }
            TypedPattern::Variable {
                symbol_id,
                source_location,
                ..
            } => {
                // Variable pattern always matches and creates a binding
                let match_expr = HirExpr::new(
                    HirExprKind::Variable {
                        symbol: match_var,
                        capture_mode: None,
                    },
                    match_type,
                    self.current_lifetime,
                    *source_location,
                );
                bindings.push((*symbol_id, match_expr));
                self.make_bool_literal(true)
            }
            TypedPattern::Literal {
                value,
                source_location,
            } => {
                // Literal pattern: match_var == literal
                let match_expr = HirExpr::new(
                    HirExprKind::Variable {
                        symbol: match_var,
                        capture_mode: None,
                    },
                    match_type,
                    self.current_lifetime,
                    *source_location,
                );
                HirExpr::new(
                    HirExprKind::Binary {
                        op: HirBinaryOp::Eq,
                        lhs: Box::new(match_expr),
                        rhs: Box::new(self.lower_expression(value)),
                    },
                    self.get_bool_type(),
                    self.current_lifetime,
                    *source_location,
                )
            }
            TypedPattern::Constructor {
                constructor,
                args,
                source_location,
                ..
            } => {
                // Constructor pattern: check type and extract fields
                // BACKLOG: Need proper enum variant checking
                // This requires:
                // 1. Runtime type information for enum variants
                // 2. Field extraction from enum constructors
                // 3. Nested pattern matching for constructor arguments

                // For now, create a placeholder that always fails
                self.add_error(
                    "Constructor patterns not yet supported in desugaring",
                    *source_location,
                );
                self.make_bool_literal(false)
            }
            TypedPattern::Array {
                elements,
                rest,
                source_location,
                ..
            } => {
                // Array pattern: check length and elements
                // BACKLOG: Need proper array pattern matching
                // This requires:
                // 1. Array length checking
                // 2. Element extraction and matching
                // 3. Rest pattern handling

                self.add_error(
                    "Array patterns not yet supported in desugaring",
                    *source_location,
                );
                self.make_bool_literal(false)
            }
            TypedPattern::Object {
                fields,
                source_location,
                ..
            } => {
                // Object pattern: check fields
                // BACKLOG: Need proper object pattern matching
                // This requires:
                // 1. Field existence checking
                // 2. Field extraction and matching
                // 3. Nested pattern matching for field values

                self.add_error(
                    "Object patterns not yet supported in desugaring",
                    *source_location,
                );
                self.make_bool_literal(false)
            }
            TypedPattern::Guard { pattern, guard } => {
                // Guard pattern: pattern && guard
                let (pattern_cond, pattern_bindings) =
                    self.pattern_to_condition(pattern, match_var, match_type);
                bindings.extend(pattern_bindings);

                HirExpr::new(
                    HirExprKind::Binary {
                        op: HirBinaryOp::And,
                        lhs: Box::new(pattern_cond),
                        rhs: Box::new(self.lower_expression(guard)),
                    },
                    self.get_bool_type(),
                    self.current_lifetime,
                    guard.source_location,
                )
            }
            TypedPattern::Extractor {
                source_location, ..
            } => {
                // Extractor pattern: needs special handling
                // BACKLOG: Extractor patterns require method calls
                self.add_error(
                    "Extractor patterns not yet supported in desugaring",
                    *source_location,
                );
                self.make_bool_literal(false)
            }
        };

        (condition, bindings)
    }

    /// Extract function metadata
    fn extract_function_metadata(&self, metadata: &FunctionMetadata) -> Vec<HirAttribute> {
        let mut attrs = Vec::new();

        // Extract complexity score as metadata
        if metadata.complexity_score > 0 {
            let complexity_name = self.string_interner.intern("complexity");
            attrs.push(HirAttribute {
                name: complexity_name,
                args: vec![HirAttributeArg::Literal(HirLiteral::Int(
                    metadata.complexity_score as i64,
                ))],
            });
        }

        // Extract override marker
        if metadata.is_override {
            let override_name = self.string_interner.intern("override");
            attrs.push(HirAttribute {
                name: override_name,
                args: vec![],
            });
        }

        // Extract recursive marker
        if metadata.is_recursive {
            let recursive_name = self.string_interner.intern("recursive");
            attrs.push(HirAttribute {
                name: recursive_name,
                args: vec![],
            });
        }

        attrs
    }

    /// Lower a switch case value to a pattern
    fn lower_case_value_pattern(&mut self, expr: &TypedExpression) -> HirPattern {
        // Convert constant expression to pattern
        match &expr.kind {
            TypedExpressionKind::Literal { value } => {
                HirPattern::Literal(self.lower_literal(value))
            }
            // Simple enum variant without parameters (e.g., case Red:)
            TypedExpressionKind::Variable { symbol_id } => {
                if let Some(sym) = self.symbol_table.get_symbol(*symbol_id) {
                    if sym.kind == crate::tast::symbols::SymbolKind::EnumVariant {
                        // Find the parent enum type
                        let enum_type = self
                            .symbol_table
                            .find_parent_enum_for_constructor(*symbol_id)
                            .and_then(|parent_id| self.symbol_table.get_symbol(parent_id))
                            .map(|parent_sym| parent_sym.type_id)
                            .unwrap_or(expr.expr_type);
                        return HirPattern::Constructor {
                            enum_type,
                            variant: sym.name,
                            fields: vec![],
                        };
                    }
                }
                HirPattern::Wildcard
            }
            // Enum constructor with parameters (e.g., case Ok(_):, case Some(x):)
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => {
                if let TypedExpressionKind::Variable { symbol_id } = &function.kind {
                    if let Some(sym) = self.symbol_table.get_symbol(*symbol_id) {
                        if sym.kind == crate::tast::symbols::SymbolKind::EnumVariant {
                            let enum_type = self
                                .symbol_table
                                .find_parent_enum_for_constructor(*symbol_id)
                                .and_then(|parent_id| self.symbol_table.get_symbol(parent_id))
                                .map(|parent_sym| parent_sym.type_id)
                                .unwrap_or(function.expr_type);
                            let fields: Vec<HirPattern> = arguments
                                .iter()
                                .map(|arg| self.lower_case_value_pattern(arg))
                                .collect();
                            return HirPattern::Constructor {
                                enum_type,
                                variant: sym.name,
                                fields,
                            };
                        }
                    }
                }
                HirPattern::Wildcard
            }
            // Pattern placeholder from TAST (constructor patterns with params like Ok(_))
            TypedExpressionKind::PatternPlaceholder {
                pattern,
                variable_bindings,
                ..
            } => self.lower_parser_pattern_to_hir_with_bindings(pattern, variable_bindings),
            // Null expression is used as placeholder for wildcard patterns
            TypedExpressionKind::Null => HirPattern::Wildcard,
            _ => HirPattern::Wildcard,
        }
    }

    /// The enum constructor a `case Name(...)` pattern names. A class may
    /// share the name, so only constructors are candidates; a qualifier
    /// (`Op.Name`) selects the enum, and among several the arity decides.
    fn pattern_constructor_symbol(
        &self,
        path: &parser::TypePath,
        arity: usize,
    ) -> Option<&crate::tast::symbols::Symbol> {
        use crate::tast::symbols::SymbolKind;
        let name = self.string_interner.intern(&path.name);
        let qualifier = path
            .sub
            .as_ref()
            .map(|_| path.name.as_str())
            .or_else(|| path.package.last().map(String::as_str));
        let parent_name = |symbol: &crate::tast::symbols::Symbol| {
            self.symbol_table
                .find_parent_enum_for_constructor(symbol.id)
                .and_then(|parent| self.symbol_table.get_symbol(parent))
                .and_then(|parent| self.string_interner.get(parent.name))
        };
        let lookup_name = path
            .sub
            .as_deref()
            .map(|sub| self.string_interner.intern(sub))
            .unwrap_or(name);
        let mut candidates = self
            .symbol_table
            .find_symbols_named(lookup_name, |s| s.kind == SymbolKind::EnumVariant);
        if let Some(qualifier) = qualifier {
            let qualified: Vec<_> = candidates
                .iter()
                .copied()
                .filter(|s| parent_name(s) == Some(qualifier))
                .collect();
            if !qualified.is_empty() {
                candidates = qualified;
            }
        }
        // The switched value's own enum, through `Null<E>` and aliases.
        if candidates.len() > 1
            && let Some(subject) = self.pattern_subject
        {
            let subject_enum = {
                let table = self.type_table.borrow();
                let mut current = subject;
                let mut steps = 0;
                loop {
                    steps += 1;
                    match table.get(current).map(|t| &t.kind) {
                        Some(crate::tast::TypeKind::Optional { inner_type }) if steps < 16 => {
                            current = *inner_type
                        }
                        Some(crate::tast::TypeKind::TypeAlias { target_type, .. })
                            if steps < 16 =>
                        {
                            current = *target_type
                        }
                        Some(crate::tast::TypeKind::Enum { symbol_id, .. }) => {
                            break Some(*symbol_id);
                        }
                        _ => break None,
                    }
                }
            };
            if let Some(subject_enum) = subject_enum
                && let Some(found) = candidates.iter().copied().find(|s| {
                    self.symbol_table.find_parent_enum_for_constructor(s.id) == Some(subject_enum)
                })
            {
                return Some(found);
            }
        }
        if candidates.len() > 1 {
            let in_scope = self
                .symbol_table
                .lookup_symbol(crate::tast::ScopeId::first(), lookup_name)
                .filter(|s| s.kind == SymbolKind::EnumVariant)
                .map(|s| s.id);
            if let Some(found) = candidates.iter().find(|s| Some(s.id) == in_scope) {
                return Some(found);
            }
            let fitting: Vec<_> = candidates
                .iter()
                .copied()
                .filter(|s| {
                    matches!(
                        self.type_table.borrow().get(s.type_id).map(|t| &t.kind),
                        Some(crate::tast::TypeKind::Function { params, .. }) if params.len() == arity
                    )
                })
                .collect();
            if fitting.len() == 1 {
                return fitting.into_iter().next();
            }
        }
        candidates.into_iter().next()
    }

    /// Convert a parser::Pattern to HirPattern for switch case matching
    fn lower_parser_pattern_to_hir(&mut self, pattern: &parser::Pattern) -> HirPattern {
        self.lower_parser_pattern_to_hir_with_bindings(pattern, &[])
    }

    /// Convert a parser::Pattern to HirPattern using pre-resolved variable bindings
    fn lower_parser_pattern_to_hir_with_bindings(
        &mut self,
        pattern: &parser::Pattern,
        variable_bindings: &[(InternedString, SymbolId)],
    ) -> HirPattern {
        match pattern {
            parser::Pattern::Constructor { path, params } => {
                let name_interned = self.string_interner.intern(&path.name);
                // Look up the enum variant symbol
                if let Some(sym) = self.pattern_constructor_symbol(path, params.len()) {
                    let sym_id = sym.id;
                    if sym.kind == crate::tast::symbols::SymbolKind::EnumVariant {
                        let enum_type = self
                            .symbol_table
                            .find_parent_enum_for_constructor(sym_id)
                            .and_then(|parent_id| self.symbol_table.get_symbol(parent_id))
                            .map(|parent_sym| parent_sym.type_id)
                            .unwrap_or(TypeId::invalid());
                        let fields: Vec<HirPattern> = params
                            .iter()
                            .map(|p| {
                                self.lower_parser_pattern_to_hir_with_bindings(p, variable_bindings)
                            })
                            .collect();
                        return HirPattern::Constructor {
                            enum_type,
                            variant: name_interned,
                            fields,
                        };
                    }
                }
                HirPattern::Wildcard
            }
            parser::Pattern::Underscore => HirPattern::Wildcard,
            parser::Pattern::Var(name) => {
                // Variable patterns bind the matched value
                let name_interned = self.string_interner.intern(name);

                // First check pre-resolved bindings from AST lowering (most reliable)
                if let Some((_, sym_id)) =
                    variable_bindings.iter().find(|(n, _)| *n == name_interned)
                {
                    return HirPattern::Variable {
                        name: name_interned,
                        symbol: *sym_id,
                    };
                }

                // Not bound by AST lowering: a constructor with no arguments.
                let bare = parser::TypePath {
                    package: Vec::new(),
                    name: name.clone(),
                    sub: None,
                };
                if let Some(sym) = self
                    .pattern_constructor_symbol(&bare, 0)
                    .filter(|s| s.kind == crate::tast::symbols::SymbolKind::EnumVariant)
                {
                    let enum_type = self
                        .symbol_table
                        .find_parent_enum_for_constructor(sym.id)
                        .and_then(|parent_id| self.symbol_table.get_symbol(parent_id))
                        .map(|parent_sym| parent_sym.type_id)
                        .unwrap_or(TypeId::invalid());
                    return HirPattern::Constructor {
                        enum_type,
                        variant: name_interned,
                        fields: Vec::new(),
                    };
                }

                // Fall back to scope-based lookup
                let found = self
                    .symbol_table
                    .lookup_symbol(self.current_scope, name_interned)
                    .map(|s| s.id)
                    .or_else(|| {
                        // Search all symbols for a variable with this name.
                        // Use max_by_key on SymbolId to get the most recently created
                        // symbol, ensuring deterministic behavior regardless of
                        // BTreeMap iteration order.
                        self.symbol_table
                            .all_symbols()
                            .filter(|s| {
                                s.name == name_interned
                                    && s.kind == crate::tast::symbols::SymbolKind::Variable
                            })
                            .max_by_key(|s| s.id)
                            .map(|s| s.id)
                    });
                if let Some(sym_id) = found {
                    HirPattern::Variable {
                        name: name_interned,
                        symbol: sym_id,
                    }
                } else {
                    HirPattern::Wildcard
                }
            }
            parser::Pattern::Const(expr) => {
                // Best effort: try to lower as a literal
                HirPattern::Wildcard
            }
            parser::Pattern::Null => HirPattern::Wildcard,
            parser::Pattern::Or(alternatives) => {
                // Preserve every alternative so MIR's pattern-test path can
                // emit a real OR (each alternative's discriminant check
                // bitwise-ORed together) AND the exhaustiveness checker
                // sees each variant covered. Without this branch the
                // wildcard fallthrough below collapsed `A | B` into a
                // wildcard, which both broke exhaustiveness ("missing
                // variants: B") and caused a SIGILL at runtime because
                // the supposed-wildcard arm ran on every value but its
                // body had only been bound for `A`'s field shape.
                let lowered: Vec<HirPattern> = alternatives
                    .iter()
                    .map(|p| self.lower_parser_pattern_to_hir_with_bindings(p, variable_bindings))
                    .collect();
                HirPattern::Or(lowered)
            }
            _ => HirPattern::Wildcard,
        }
    }

    /// Convert a single statement to a block
    fn lower_statement_as_block(&mut self, stmt: &TypedStatement) -> HirBlock {
        HirBlock {
            statements: vec![self.lower_statement(stmt)],
            expr: None,
            scope: self.current_scope,
        }
    }

    /// Convert statements to an expression
    fn lower_statements_as_expr(&mut self, stmts: &[TypedStatement]) -> HirExpr {
        let block = self.lower_block(stmts);
        HirExpr::new(
            HirExprKind::Block(block),
            self.get_dynamic_type(), // Block type will be inferred
            self.current_lifetime,
            SourceLocation::unknown(),
        )
    }

    /// Look up method type from symbol table
    fn lookup_method_type(&mut self, method_symbol: SymbolId, receiver_type: TypeId) -> TypeId {
        // Try to get the method's type from the symbol table
        if let Some(symbol_info) = self.symbol_table.get_symbol(method_symbol) {
            if symbol_info.type_id != TypeId::invalid() {
                return symbol_info.type_id;
            }
        }

        // Fallback: return the receiver type (method should return something compatible)
        self.add_error(
            &format!("Method type not found for symbol {:?}", method_symbol),
            SourceLocation::unknown(),
        );
        receiver_type
    }

    /// Look up enum type from constructor symbol
    fn lookup_enum_type(&mut self, constructor: SymbolId) -> TypeId {
        // Look up the constructor's parent enum type
        if let Some(symbol_info) = self.symbol_table.get_symbol(constructor) {
            if symbol_info.type_id != TypeId::invalid() {
                // The constructor's type should reference the enum
                return symbol_info.type_id;
            }
        }

        self.add_error(
            &format!("Enum type not found for constructor {:?}", constructor),
            SourceLocation::unknown(),
        );
        self.get_dynamic_type() // Fallback to dynamic
    }

    /// Rank the overload's parameters against the operands it receives.
    /// `nulls` marks a `null` literal operand of `==`/`!=`, which only an
    /// explicit `Null<T>` parameter accepts.
    fn operator_method_score(
        &self,
        method: SymbolId,
        left_ty: TypeId,
        right_ty: TypeId,
        nulls: [bool; 2],
    ) -> Option<u32> {
        let Some(info) = self.symbol_table.get_symbol(method) else {
            return Some(0);
        };
        let is_static = info
            .flags
            .contains(crate::tast::symbols::SymbolFlags::STATIC);
        let table = self.type_table.borrow();
        let Some(TypeKind::Function { params, .. }) = table.get(info.type_id).map(|t| &t.kind)
        else {
            return Some(0);
        };
        if !is_static && nulls[0] {
            return None;
        }
        let (operands, nulls) = if is_static {
            (vec![left_ty, right_ty], vec![nulls[0], nulls[1]])
        } else {
            (vec![right_ty], vec![nulls[1]])
        };
        params
            .iter()
            .zip(operands)
            .zip(nulls)
            .try_fold(0, |score, ((formal, actual), is_null)| {
                if is_null
                    && !matches!(
                        table.get(*formal).map(|t| &t.kind),
                        Some(TypeKind::Optional { .. })
                    )
                {
                    return None;
                }
                Some(score + table.operator_operand_score(*formal, actual)?)
            })
    }

    /// A static @:op method of the right operand's abstract that takes the
    /// operands in source order: `int + a` through `f(a:A, b:A)`.
    fn find_source_order_operator_method(
        &self,
        right_type: TypeId,
        left_ty: TypeId,
        right_ty: TypeId,
        operator: &BinaryOperator,
        nulls: [bool; 2],
    ) -> Option<(SymbolId, SymbolId, bool)> {
        let owner = {
            let table = self.type_table.borrow();
            let mut ty = right_type;
            for _ in 0..16 {
                match table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract { symbol_id, .. }) => *symbol_id,
                _ => return None,
            }
        };
        let methods = self
            .class_operator_methods
            .get(&(owner, Self::op_key_for_binary(operator)))?;
        methods
            .iter()
            .filter(|method| {
                self.symbol_table
                    .get_symbol(**method)
                    .is_some_and(|m| m.flags.contains(crate::tast::symbols::SymbolFlags::STATIC))
            })
            .filter_map(|method| {
                Some((
                    *method,
                    self.operator_method_score(*method, left_ty, right_ty, nulls)?,
                ))
            })
            .fold(None, |best: Option<(SymbolId, u32)>, (method, score)| {
                if best.is_none_or(|(_, prev)| score > prev) {
                    Some((method, score))
                } else {
                    best
                }
            })
            .map(|(method, _)| (method, owner, false))
    }

    /// Whether a binary lowers as a call to an `@:op` method with a body,
    /// rather than as a plain binary.
    fn dispatches_operator_method(
        &self,
        operator: &BinaryOperator,
        left: &TypedExpression,
        right: &TypedExpression,
    ) -> bool {
        let arithmetic = matches!(
            operator,
            BinaryOperator::Add | BinaryOperator::Sub | BinaryOperator::Mul | BinaryOperator::Div
        );
        self.find_binary_operator_method(
            left.expr_type,
            right.expr_type,
            operator,
            false,
            [false, false],
        )
        .or_else(|| {
            self.find_binary_operator_method(
                right.expr_type,
                left.expr_type,
                operator,
                true,
                [false, false],
            )
        })
        .is_some_and(|(method, owner, _)| {
            // SIMD vector arithmetic markers lower as a plain binary.
            let simd = arithmetic
                && self
                    .symbol_table
                    .get_symbol(owner)
                    .and_then(|s| self.string_interner.get(s.name))
                    .is_some_and(|n| n.starts_with("SIMD"));
            !self.native_abstract_operators.contains(&method) && !simd
        })
    }

    /// Find a method with matching @:op metadata for a binary operator.
    /// Returns (method_symbol, owner_symbol, is_class) if found.
    /// Owner is the abstract symbol or class symbol that declares the method.
    fn find_binary_operator_method(
        &self,
        operand_type: TypeId,
        other_type: TypeId,
        operator: &BinaryOperator,
        commutative_only: bool,
        nulls: [bool; 2],
    ) -> Option<(SymbolId, SymbolId, bool)> {
        let type_table = self.type_table.borrow();
        let mut operand = operand_type;
        for _ in 0..16 {
            match type_table.get(operand).map(|t| &t.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => operand = *target_type,
                _ => break,
            }
        }
        let type_info = type_table.get(operand)?;
        let (owner_symbol, is_class) = match &type_info.kind {
            TypeKind::Abstract { symbol_id, .. } => (*symbol_id, false),
            TypeKind::Class { symbol_id, .. } => (*symbol_id, true),
            _ => return None,
        };
        drop(type_table);

        // Cross-file index: covers stdlib classes/abstracts (Tensor, SIMD4f, etc.)
        // that are declared in a different file from the one being lowered.
        let key = Self::op_key_for_binary(operator);
        if let Some(methods) = self
            .class_operator_methods
            .get(&(owner_symbol, key.clone()))
        {
            let mut best = None;
            for method in methods {
                if commutative_only && !self.commutative_operator_methods.contains(method) {
                    continue;
                }
                if let Some(score) =
                    self.operator_method_score(*method, operand_type, other_type, nulls)
                {
                    if best.is_none_or(|(_, prev)| score > prev) {
                        best = Some((*method, score));
                    }
                }
            }
            return best.map(|(method, _)| (method, owner_symbol, is_class));
        }

        // Same-file fallback (kept for safety; the index above already covers
        // current_file when seeded with `current` parameter).
        let current_file = self.current_file?;

        if is_class {
            for class_def in &current_file.classes {
                if class_def.symbol_id != owner_symbol {
                    continue;
                }
                for method in &class_def.methods {
                    for (op_str, _params) in &method.metadata.operator_metadata {
                        if let Some(parsed_op) = Self::parse_operator_from_metadata(op_str) {
                            if std::mem::discriminant(&parsed_op)
                                == std::mem::discriminant(operator)
                            {
                                return Some((method.symbol_id, owner_symbol, true));
                            }
                        }
                    }
                }
            }
            return None;
        }

        for abstract_def in &current_file.abstracts {
            if abstract_def.symbol_id != owner_symbol {
                continue;
            }
            for method in &abstract_def.methods {
                if method.body.is_empty() {
                    continue;
                }
                for (op_str, _params) in &method.metadata.operator_metadata {
                    if let Some(parsed_op) = Self::parse_operator_from_metadata(op_str) {
                        if std::mem::discriminant(&parsed_op) == std::mem::discriminant(operator) {
                            return Some((method.symbol_id, owner_symbol, false));
                        }
                    }
                }
            }
        }

        None
    }

    /// Parse operator metadata string to extract the operator type
    /// Format: "<ident> <Op> <ident>" for binary, "<Op><ident>" for unary
    /// e.g. "lhs Add rhs" → Some(BinaryOperator::Add) with 2 operands
    fn parse_operator_from_metadata(op_str: &str) -> Option<BinaryOperator> {
        // Split the string into tokens
        let tokens: Vec<&str> = op_str.split_whitespace().collect();

        // Binary operator pattern: "ident Op ident" (3 tokens)
        if tokens.len() == 3 {
            // Middle token should be the operator
            let operator = tokens[1];

            // Match against known binary operators
            match operator {
                "Add" => Some(BinaryOperator::Add),
                "Ushr" => Some(BinaryOperator::Ushr),
                "Shr" => Some(BinaryOperator::Shr),
                "Shl" => Some(BinaryOperator::Shl),
                "BitXor" => Some(BinaryOperator::BitXor),
                "BitOr" => Some(BinaryOperator::BitOr),
                "BitAnd" => Some(BinaryOperator::BitAnd),
                "AndAssign" => Some(BinaryOperator::AndAssign),
                "OrAssign" => Some(BinaryOperator::OrAssign),
                "XorAssign" => Some(BinaryOperator::XorAssign),
                "ShlAssign" => Some(BinaryOperator::ShlAssign),
                "ShrAssign" => Some(BinaryOperator::ShrAssign),
                "UshrAssign" => Some(BinaryOperator::UshrAssign),
                "ModAssign" => Some(BinaryOperator::ModAssign),
                "DivAssign" => Some(BinaryOperator::DivAssign),
                "MulAssign" => Some(BinaryOperator::MulAssign),
                "SubAssign" => Some(BinaryOperator::SubAssign),
                "AddAssign" => Some(BinaryOperator::AddAssign),
                "Sub" => Some(BinaryOperator::Sub),
                "Mul" => Some(BinaryOperator::Mul),
                "Div" => Some(BinaryOperator::Div),
                "Mod" => Some(BinaryOperator::Mod),
                "Eq" => Some(BinaryOperator::Eq),
                "NotEq" | "Ne" => Some(BinaryOperator::Ne),
                "Lt" => Some(BinaryOperator::Lt),
                "Le" => Some(BinaryOperator::Le),
                "Gt" => Some(BinaryOperator::Gt),
                "Ge" => Some(BinaryOperator::Ge),
                "In" => Some(BinaryOperator::In),
                _ => {
                    warn!(
                        "WARNING: Unknown binary operator in metadata: '{}'",
                        operator
                    );
                    None
                }
            }
        } else {
            // Not a valid binary operator pattern
            warn!(
                "WARNING: Invalid binary operator pattern (expected 3 tokens, got {}): '{}'",
                tokens.len(),
                op_str
            );
            None
        }
    }

    /// Find a method with matching @:op metadata for a unary operator
    /// Returns (method_symbol, abstract_symbol) if found
    fn find_unary_operator_method(
        &self,
        operand_type: TypeId,
        operator: &UnaryOperator,
    ) -> Option<(SymbolId, SymbolId)> {
        // Check if this type is an abstract type, through any typedef.
        let type_table = self.type_table.borrow();
        let mut ty = operand_type;
        for _ in 0..4 {
            match type_table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                _ => break,
            }
        }
        let type_info = type_table.get(ty)?;
        let abstract_symbol = match &type_info.kind {
            TypeKind::Abstract { symbol_id, .. } => *symbol_id,
            _ => return None, // Not an abstract type
        };
        drop(type_table);

        // Int32 and Int64 use native integer storage in MIR. Their portable
        // Haxe bodies must not replace native unary lowering (in particular,
        // a by-value call cannot implement their writes to `this`).
        if self
            .symbol_table
            .get_symbol(abstract_symbol)
            .is_some_and(|s| {
                crate::tast::core::is_haxe_std_type(s, self.string_interner, &["Int32", "Int64"])
            })
        {
            return None;
        }
        if let Some(method) = self
            .class_operator_methods
            .get(&(abstract_symbol, format!("{operator:?}")))
            .and_then(|methods| methods.first())
        {
            return Some((*method, abstract_symbol));
        }
        let current_file = self.current_file?;

        // Search all abstracts for the one matching our symbol
        for abstract_def in &current_file.abstracts {
            if abstract_def.symbol_id != abstract_symbol {
                continue;
            }

            // Found the abstract, now search for a method with matching @:op metadata
            for method in &abstract_def.methods {
                // A declaration without a body requests the underlying operation.
                if method.body.is_empty() {
                    continue;
                }
                for (op_str, _params) in &method.metadata.operator_metadata {
                    if let Some(parsed_op) = Self::parse_unary_operator_from_metadata(op_str) {
                        // Compare using discriminant to match operator variants
                        if std::mem::discriminant(&parsed_op) == std::mem::discriminant(operator) {
                            // debug!(": Matched unary operator {:?} to method {} with metadata '{}'",
                            //           operator, self.string_interner.get(method.name).unwrap_or("<unknown>"), op_str);
                            return Some((method.symbol_id, abstract_symbol));
                        }
                    }
                }
            }
        }

        None
    }

    /// Parse unary operator metadata string to extract the operator type
    /// Format: "<Op><ident>" for prefix unary, "<ident><Op>" for postfix
    /// e.g. "Negvalue" → Some(UnaryOperator::Neg)
    /// e.g. "valuePreInc" → Some(UnaryOperator::PreInc)
    fn parse_unary_operator_from_metadata(op_str: &str) -> Option<UnaryOperator> {
        // Try to match unary operators
        // Common patterns:
        // - "Neg<ident>" for negation: -A
        // - "Not<ident>" for logical not: !A
        // - "BitNot<ident>" for bitwise not: ~A
        // - "PreInc<ident>" for pre-increment: ++A
        // - "<ident>PostInc" for post-increment: A++
        // - "PreDec<ident>" for pre-decrement: --A
        // - "<ident>PostDec" for post-decrement: A--

        if op_str.starts_with("Neg") {
            Some(UnaryOperator::Neg)
        } else if op_str.starts_with("Not") && !op_str.starts_with("NotEq") {
            // Careful: "NotEq" is a binary operator, "Not" is unary
            Some(UnaryOperator::Not)
        } else if op_str.starts_with("BitNot") {
            Some(UnaryOperator::BitNot)
        } else if op_str.starts_with("PreInc") || op_str.contains("PreInc") {
            Some(UnaryOperator::PreInc)
        } else if op_str.ends_with("PostInc") || op_str.contains("PostInc") {
            Some(UnaryOperator::PostInc)
        } else if op_str.starts_with("PreDec") || op_str.contains("PreDec") {
            Some(UnaryOperator::PreDec)
        } else if op_str.ends_with("PostDec") || op_str.contains("PostDec") {
            Some(UnaryOperator::PostDec)
        } else {
            // Not a recognized unary operator pattern
            None
        }
    }

    /// `receiver.method(args)` as a HIR call, for an `@:arrayAccess` method
    /// that could not be inlined (an imported abstract's, or a body that is
    /// more than one expression).
    fn call_abstract_method(
        &mut self,
        receiver: &TypedExpression,
        method: SymbolId,
        arguments: &[TypedExpression],
        result_type: TypeId,
        location: SourceLocation,
    ) -> HirExpr {
        let completed = self.with_pos_infos(method, arguments, location);
        let arguments = completed.as_deref().unwrap_or(arguments);
        let mut args = vec![self.lower_expression(receiver)];
        args.extend(arguments.iter().map(|a| self.lower_expression(a)));
        HirExpr::new(
            HirExprKind::Call {
                target: CallTarget::Method { method },
                callee: Box::new(HirExpr::new(
                    HirExprKind::Variable {
                        symbol: method,
                        capture_mode: None,
                    },
                    result_type,
                    self.current_lifetime,
                    location,
                )),
                type_args: self.abstract_method_type_args(receiver.expr_type, method, arguments),
                args,
                is_method: true,
            },
            result_type,
            self.current_lifetime,
            location,
        )
    }

    /// The type argument of a method whose one type parameter is the whole
    /// type of some of its parameters, bound by the first such argument.
    /// A Dynamic argument binds it too, so its box reaches the body as a box.
    /// Only over a receiver without type arguments, whose method signature
    /// can mention no type parameter but the method's own.
    fn abstract_method_type_args(
        &self,
        receiver: TypeId,
        method: SymbolId,
        arguments: &[TypedExpression],
    ) -> Vec<TypeId> {
        let Some(fn_type) = self.symbol_table.get_symbol(method).map(|s| s.type_id) else {
            return Vec::new();
        };
        let table = self.type_table.borrow();
        match table.get(receiver).map(|t| &t.kind) {
            Some(TypeKind::Abstract { type_args, .. }) if type_args.is_empty() => {}
            _ => return Vec::new(),
        }
        let Some(TypeKind::Function { params, .. }) = table.get(fn_type).map(|t| &t.kind) else {
            return Vec::new();
        };
        let mut bound: Option<(SymbolId, TypeId)> = None;
        for (param, argument) in params.iter().zip(arguments) {
            let Some(TypeKind::TypeParameter { symbol_id, .. }) =
                table.get(*param).map(|t| &t.kind)
            else {
                continue;
            };
            match bound {
                None => bound = Some((*symbol_id, argument.expr_type)),
                Some((var, _)) if var == *symbol_id => {}
                Some(_) => return Vec::new(),
            }
        }
        bound.map(|(_, ty)| vec![ty]).unwrap_or_default()
    }

    /// `get`/`set` of `EnumValueMap`, the map class written in Haxe:
    /// `Map<K, V>` resolves to it directly, so `m[k]` never sees the `Map`
    /// abstract's `@:arrayAccess` methods.
    fn class_map_access_method(&self, operand_type: TypeId, method_name: &str) -> Option<SymbolId> {
        let class_of = |ty: TypeId| match self.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Class { symbol_id, .. }) => Some(*symbol_id),
            _ => None,
        };
        let mut class = class_of(operand_type)?;
        let name = self.symbol_table.get_symbol(class)?.name;
        if self.string_interner.get(name) != Some("EnumValueMap") {
            return None;
        }
        for _ in 0..8 {
            let scope = self.symbol_table.get_symbol(class)?.scope_id;
            if let Some(method) = self
                .symbol_table
                .symbols_in_scope(scope)
                .into_iter()
                .find(|s| {
                    s.kind == crate::tast::SymbolKind::Function
                        && !s.is_static()
                        && self.string_interner.get(s.name) == Some(method_name)
                })
            {
                return Some(method.id);
            }
            class = class_of(self.symbol_table.get_class_super_type(class)?)?;
        }
        None
    }

    /// `m[k] = v` on `EnumValueMap` as `m.set(k, v)`.
    fn class_map_set(
        &mut self,
        assignment: &TypedExpression,
        map: &TypedExpression,
        key: &TypedExpression,
        value: &TypedExpression,
    ) -> Option<HirExpr> {
        let set = self.class_map_access_method(map.expr_type, "set")?;
        let call = TypedExpression {
            kind: TypedExpressionKind::MethodCall {
                receiver: Box::new(map.clone()),
                method_symbol: set,
                type_arguments: Vec::new(),
                arguments: vec![key.clone(), value.clone()],
                is_optional: false,
            },
            expr_type: self.get_void_type(),
            ..assignment.clone()
        };
        Some(self.lower_expression(&call))
    }

    /// `[k => v, ...]` typed `EnumValueMap`: the class, built as `new Map<K, V>()`
    /// builds it and filled through its `set`, so every map of that type is one.
    fn class_map_literal(
        &mut self,
        expr: &TypedExpression,
        entries: &[TypedMapEntry],
    ) -> Option<HirExpr> {
        let set = self.class_map_access_method(expr.expr_type, "set")?;
        let (class_symbol, type_arguments) = match self
            .type_table
            .borrow()
            .get(expr.expr_type)
            .map(|t| &t.kind)
        {
            Some(TypeKind::Class {
                symbol_id,
                type_args,
            }) => (*symbol_id, type_args.clone()),
            _ => return None,
        };
        let class_name = self
            .symbol_table
            .get_symbol(class_symbol)
            .map(|s| s.qualified_name.unwrap_or(s.name));
        let construction = TypedExpression {
            kind: TypedExpressionKind::New {
                class_type: expr.expr_type,
                type_arguments,
                arguments: Vec::new(),
                class_name,
            },
            ..expr.clone()
        };
        let location = expr.source_location;
        let mut statements = Vec::with_capacity(entries.len() + 1);
        let constructed = self.lower_expression(&construction);
        let map = self.bind_hir_operand(constructed, &mut statements);
        let void = self.get_void_type();
        for entry in entries {
            let args = vec![
                map.clone(),
                self.lower_expression(&entry.key),
                self.lower_expression(&entry.value),
            ];
            let callee = HirExpr::new(
                HirExprKind::Variable {
                    symbol: set,
                    capture_mode: None,
                },
                void,
                self.current_lifetime,
                location,
            );
            statements.push(HirStatement::Expr(HirExpr::new(
                HirExprKind::Call {
                    target: CallTarget::Method { method: set },
                    callee: Box::new(callee),
                    type_args: Vec::new(),
                    args,
                    is_method: true,
                },
                void,
                self.current_lifetime,
                location,
            )));
        }
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(statements, map, self.current_scope)),
            expr.expr_type,
            self.current_lifetime,
            location,
        ))
    }

    /// Find a method with @:arrayAccess metadata for array access operations
    /// Returns (method_symbol, abstract_symbol) if found
    /// method_name should be "get" for read access or "set" for write access
    /// `x.name` (or `x.name = value`) on an abstract with no member of that
    /// name, through its `@:op(a.b)` method: `x.resolve("name"[, value])`.
    fn resolve_operator_call(
        &mut self,
        object: &TypedExpression,
        field_symbol: SymbolId,
        value: Option<&TypedExpression>,
        expr: &TypedExpression,
    ) -> Option<HirExpr> {
        let arity = if value.is_some() { 2 } else { 1 };
        let resolver =
            self.resolve_operator_method(self.resolved_type(object), field_symbol, arity)?;
        let (method_symbol, result_type) = (resolver.method, resolver.result_type);
        let name = self.symbol_table.get_symbol(field_symbol)?.name;
        let name_literal = TypedExpression {
            kind: TypedExpressionKind::Literal {
                value: crate::tast::node::LiteralValue::String(
                    self.string_interner.get(name)?.to_string(),
                ),
            },
            expr_type: self.type_table.borrow().string_type(),
            ..expr.clone()
        };
        let mut args = vec![name_literal];
        args.extend(value.cloned());
        let last = resolver.defaults.len().saturating_sub(1);
        for (i, (ty, default)) in resolver.defaults.into_iter().enumerate() {
            args.push(default.unwrap_or_else(|| {
                if i == last && self.is_pos_infos(ty) {
                    self.pos_infos_at(expr.source_location)
                } else {
                    TypedExpression {
                        expr_type: ty,
                        kind: TypedExpressionKind::Null,
                        ..expr.clone()
                    }
                }
            }));
        }
        let location = expr.source_location;
        if let Some(owner) = resolver.static_owner {
            // A static resolver takes the receiver as its first argument.
            args.insert(0, object.clone());
            let call = TypedExpression {
                expr_type: result_type,
                kind: TypedExpressionKind::StaticMethodCall {
                    class_symbol: owner,
                    method_symbol,
                    arguments: args,
                    type_arguments: Vec::new(),
                },
                ..expr.clone()
            };
            return Some(self.lower_expression(&call));
        }
        Some(
            self.try_inline_abstract_method(object, method_symbol, &args, result_type, location)
                .unwrap_or_else(|| {
                    self.call_abstract_method(object, method_symbol, &args, result_type, location)
                }),
        )
    }

    /// An expression's type, with a field read through `@:op(a.b)` taking
    /// the resolver's result type.
    fn resolved_type(&self, expr: &TypedExpression) -> TypeId {
        match &expr.kind {
            TypedExpressionKind::FieldAccess {
                object,
                field_symbol,
                is_optional: false,
            } => self
                .resolve_operator_method(self.resolved_type(object), *field_symbol, 1)
                .map_or(expr.expr_type, |r| r.result_type),
            _ => expr.expr_type,
        }
    }

    /// The non-macro `@:op(a.b)` method taking `arity` arguments besides the
    /// receiver that `field_symbol` resolves through on a receiver of
    /// `object_type`.
    fn resolve_operator_method(
        &self,
        object_type: TypeId,
        field_symbol: SymbolId,
        arity: usize,
    ) -> Option<OperatorResolver> {
        let abstract_symbol = {
            let table = self.type_table.borrow();
            let mut ty = object_type;
            for _ in 0..4 {
                match table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract { symbol_id, .. }) => *symbol_id,
                _ => return None,
            }
        };
        let name = self.symbol_table.get_symbol(field_symbol)?.name;
        let abstract_def = self
            .current_file?
            .abstracts
            .iter()
            .find(|a| a.symbol_id == abstract_symbol)
            .or_else(|| self.imported_abstracts.get(&abstract_symbol).copied())?;
        let is_member = abstract_def
            .fields
            .iter()
            .map(|f| (f.symbol_id, f.name))
            .chain(abstract_def.methods.iter().map(|m| (m.symbol_id, m.name)))
            .any(|(sym, n)| sym == field_symbol || n == name);
        if is_member {
            return None;
        }
        // A static resolver takes the receiver first; trailing optional
        // parameters take their defaults. An exact arity wins.
        let explicit = |m: &TypedFunction| arity + usize::from(m.is_static);
        let resolvers: Vec<&TypedFunction> = abstract_def
            .methods
            .iter()
            .filter(|m| {
                m.metadata
                    .operator_metadata
                    .iter()
                    .any(|(op, _)| op == "a.b")
                    && !self
                        .symbol_table
                        .get_symbol(m.symbol_id)
                        .is_some_and(|s| s.flags.contains(crate::tast::symbols::SymbolFlags::MACRO))
                    && explicit(*m) <= m.parameters.len()
                    && m.parameters[explicit(*m)..]
                        .iter()
                        .all(|p| p.is_optional || p.default_value.is_some())
            })
            .collect();
        let method = Self::preferred_operator_method(&resolvers, explicit)?;
        let defaults = method.parameters[explicit(method)..]
            .iter()
            .map(|p| (p.param_type, p.default_value.clone()))
            .collect();
        Some(OperatorResolver {
            method: method.symbol_id,
            result_type: method.return_type,
            static_owner: method.is_static.then_some(abstract_symbol),
            defaults,
        })
    }

    /// Generic Map slots hold IMap fat pointers and read through its get slot.
    fn erased_map_get(&self, mut ty: TypeId) -> Option<SymbolId> {
        let table = self.type_table.borrow();
        for _ in 0..8 {
            match &table.get(ty)?.kind {
                TypeKind::TypeAlias { target_type, .. } => ty = *target_type,
                _ => break,
            }
        }
        let TypeKind::Interface { symbol_id, .. } = &table.get(ty)?.kind else {
            return None;
        };
        let owner = self.symbol_table.get_symbol(*symbol_id)?;
        let name = self
            .string_interner
            .get(owner.qualified_name.unwrap_or(owner.name))?;
        if !matches!(name, "haxe.IMap" | "haxe.Constraints.IMap") {
            return None;
        }
        let method_name = self.intern_str(&format!("{name}.get"));
        self.symbol_table
            .resolve_qualified_name(method_name)
            .or_else(|| {
                self.symbol_table
                    .all_symbols()
                    .find(|symbol| {
                        symbol.kind == crate::tast::SymbolKind::Function
                            && symbol.qualified_name == Some(method_name)
                    })
                    .map(|symbol| symbol.id)
            })
    }

    /// The method of `abstract_def` that implements bodyless `name` through
    /// `@:native("name")`.
    fn native_implementation(
        &self,
        abstract_def: &crate::tast::node::TypedAbstract,
        name: InternedString,
    ) -> Option<SymbolId> {
        abstract_def
            .methods
            .iter()
            .filter(|m| !m.body.is_empty())
            .find(|m| {
                self.symbol_table
                    .get_symbol(m.symbol_id)
                    .is_some_and(|s| s.native_name == Some(name))
            })
            .map(|m| m.symbol_id)
    }

    fn is_pos_infos(&self, ty: TypeId) -> bool {
        crate::tast::type_resolution::is_pos_infos(
            &self.type_table.borrow(),
            self.symbol_table,
            &*self.string_interner,
            ty,
        )
    }

    /// The `haxe.PosInfos` of a call at `location` in the code lowering now.
    fn pos_infos_at(&self, location: SourceLocation) -> TypedExpression {
        let interner = &*self.string_interner;
        let package = self
            .current_file
            .and_then(|f| f.metadata.package_name.as_deref())
            .unwrap_or_default();
        let class = self
            .pos_class
            .and_then(|class| self.symbol_table.get_symbol(class))
            .and_then(|class| interner.get(class.name))
            .map(|name| {
                if package.is_empty() {
                    name.to_string()
                } else {
                    format!("{package}.{name}")
                }
            })
            .unwrap_or_default();
        let method = self
            .pos_method
            .and_then(|method| self.symbol_table.get_symbol(method))
            .and_then(|method| interner.get(method.name))
            .unwrap_or_default();
        crate::tast::type_resolution::pos_infos_literal(
            self.type_table,
            interner,
            &self.pos_file_name,
            &class,
            method,
            location,
        )
    }

    /// `arguments` for a call of `method` completed with the call site's
    /// `haxe.PosInfos`, when its omitted last parameter takes one; the
    /// optional parameters before it pass null. None when nothing is omitted.
    fn with_pos_infos(
        &self,
        method: SymbolId,
        arguments: &[TypedExpression],
        location: SourceLocation,
    ) -> Option<Vec<TypedExpression>> {
        let (count, last) = {
            let table = self.type_table.borrow();
            match &table
                .get(self.symbol_table.get_symbol(method)?.type_id)?
                .kind
            {
                TypeKind::Function { params, .. } => (params.len(), *params.last()?),
                _ => return None,
            }
        };
        if arguments.len() >= count || !self.is_pos_infos(last) {
            return None;
        }
        let mut completed = arguments.to_vec();
        let dynamic = self.type_table.borrow().dynamic_type();
        while completed.len() + 1 < count {
            completed.push(TypedExpression {
                expr_type: dynamic,
                kind: TypedExpressionKind::Null,
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::first(),
                source_location: location,
                metadata: ExpressionMetadata::default(),
            });
        }
        completed.push(self.pos_infos_at(location));
        Some(completed)
    }

    /// A method call leaving out a trailing `?pos:haxe.PosInfos`, with the
    /// call site's position passed for it.
    fn call_with_pos_infos(&self, expr: &TypedExpression) -> Option<TypedExpression> {
        let (method, arguments) = match &expr.kind {
            TypedExpressionKind::MethodCall {
                method_symbol,
                arguments,
                ..
            }
            | TypedExpressionKind::StaticMethodCall {
                method_symbol,
                arguments,
                ..
            } => (*method_symbol, arguments),
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => match &function.kind {
                TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => {
                    (*field_symbol, arguments)
                }
                TypedExpressionKind::Variable { symbol_id }
                    if self
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .is_some_and(|s| s.kind == crate::tast::SymbolKind::Function) =>
                {
                    (*symbol_id, arguments)
                }
                _ => return None,
            },
            _ => return None,
        };
        let completed = self.with_pos_infos(method, arguments, expr.source_location)?;
        let mut call = expr.clone();
        match &mut call.kind {
            TypedExpressionKind::MethodCall { arguments, .. }
            | TypedExpressionKind::StaticMethodCall { arguments, .. }
            | TypedExpressionKind::FunctionCall { arguments, .. } => *arguments = completed,
            _ => return None,
        }
        Some(call)
    }

    /// The abstract a type is, through typedefs.
    fn abstract_symbol_of(&self, ty: TypeId) -> Option<SymbolId> {
        let table = self.type_table.borrow();
        let mut ty = ty;
        for _ in 0..4 {
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                _ => break,
            }
        }
        match table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Abstract { symbol_id, .. }) => Some(*symbol_id),
            _ => None,
        }
    }

    fn abstract_declaration(&self, abstract_symbol: SymbolId) -> Option<&'a TypedAbstract> {
        self.current_file?
            .abstracts
            .iter()
            .find(|a| a.symbol_id == abstract_symbol)
            .or_else(|| self.imported_abstracts.get(&abstract_symbol).copied())
    }

    /// An abstract's `@:op(a())` method taking `arity` arguments besides the
    /// receiver: (method, abstract, is static, return type).
    fn find_call_operator_method(
        &self,
        callee_type: TypeId,
        arity: usize,
    ) -> Option<(SymbolId, SymbolId, bool, TypeId)> {
        let abstract_symbol = self.abstract_symbol_of(callee_type)?;
        let explicit = |m: &TypedFunction| arity + usize::from(m.is_static);
        let candidates: Vec<&TypedFunction> = self
            .abstract_declaration(abstract_symbol)?
            .methods
            .iter()
            .filter(|m| {
                !m.body.is_empty()
                    && m.metadata
                        .operator_metadata
                        .iter()
                        .any(|(op, _)| op == "a()")
                    && explicit(*m) <= m.parameters.len()
                    && m.parameters[explicit(*m)..]
                        .iter()
                        .all(|p| p.is_optional || p.default_value.is_some())
            })
            .collect();
        let method = Self::preferred_operator_method(&candidates, explicit)?;
        Some((
            method.symbol_id,
            abstract_symbol,
            method.is_static,
            method.return_type,
        ))
    }

    /// The implicit `@:from` / `@:to` conversion of `value` to `target` as an
    /// explicit call, when the conversion method takes a trailing
    /// `?pos:haxe.PosInfos` that the conversion site fills.
    fn conversion_with_pos_infos(
        &self,
        value: &TypedExpression,
        target: TypeId,
    ) -> Option<TypedExpression> {
        let takes_pos = |m: &TypedFunction| {
            m.parameters
                .last()
                .is_some_and(|p| self.is_pos_infos(p.param_type))
        };
        let same_type = |a: TypeId, b: TypeId| {
            let table = self.type_table.borrow();
            a == b || table.get(a).map(|t| &t.kind) == table.get(b).map(|t| &t.kind)
        };
        let source_abstract = self.abstract_symbol_of(value.expr_type);
        let target_abstract = self.abstract_symbol_of(target);
        if source_abstract == target_abstract {
            return None;
        }
        if let Some(owner) = target_abstract
            && let Some(from) = self.abstract_declaration(owner).and_then(|a| {
                a.methods.iter().find(|m| {
                    m.metadata.is_from_conversion
                        && m.is_static
                        && m.parameters.len() == 2
                        && same_type(m.parameters[0].param_type, value.expr_type)
                        && takes_pos(*m)
                })
            })
        {
            return Some(TypedExpression {
                expr_type: target,
                kind: TypedExpressionKind::StaticMethodCall {
                    class_symbol: owner,
                    method_symbol: from.symbol_id,
                    arguments: vec![value.clone()],
                    type_arguments: Vec::new(),
                },
                ..value.clone()
            });
        }
        let owner = source_abstract?;
        let to = self.abstract_declaration(owner)?.methods.iter().find(|m| {
            m.metadata.is_to_conversion
                && !m.is_static
                && m.parameters.len() == 1
                && same_type(m.return_type, target)
                && takes_pos(*m)
        })?;
        Some(TypedExpression {
            expr_type: target,
            kind: TypedExpressionKind::MethodCall {
                receiver: Box::new(value.clone()),
                method_symbol: to.symbol_id,
                arguments: Vec::new(),
                type_arguments: Vec::new(),
                is_optional: false,
            },
            ..value.clone()
        })
    }

    /// Whether `method` takes `explicit` required arguments followed only by
    /// optional parameters.
    fn takes_explicit_arguments(method: &TypedFunction, explicit: usize) -> bool {
        explicit <= method.parameters.len()
            && method.parameters[..explicit]
                .iter()
                .all(|p| !p.is_optional && p.default_value.is_none())
            && method.parameters[explicit..]
                .iter()
                .all(|p| p.is_optional || p.default_value.is_some())
    }

    /// The operator method a call with `explicit(method)` arguments binds:
    /// an exact signature of required parameters, then one whose extra
    /// parameters are optional (`?pos:haxe.PosInfos`), then any exact arity.
    fn preferred_operator_method<'f>(
        candidates: &[&'f TypedFunction],
        explicit: impl Fn(&TypedFunction) -> usize,
    ) -> Option<&'f TypedFunction> {
        let required = |m: &TypedFunction| Self::takes_explicit_arguments(m, explicit(m));
        let exact = |m: &TypedFunction| m.parameters.len() == explicit(m);
        candidates
            .iter()
            .find(|&&m| exact(m) && required(m))
            .or_else(|| candidates.iter().find(|&&m| required(m)))
            .or_else(|| candidates.iter().find(|&&m| exact(m)))
            .or_else(|| candidates.first())
            .copied()
    }

    fn find_array_access_method(
        &self,
        operand_type: TypeId,
        method_name: &str,
    ) -> Option<(SymbolId, SymbolId)> {
        // Check if this type is an abstract type, through any typedef.
        let type_table = self.type_table.borrow();
        let mut ty = operand_type;
        for _ in 0..4 {
            match type_table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                _ => break,
            }
        }
        let type_info = type_table.get(ty)?;
        let abstract_symbol = match &type_info.kind {
            TypeKind::Abstract { symbol_id, .. } => *symbol_id,
            _ => return None, // Not an abstract type
        };
        drop(type_table);

        // Get the abstract definition from the current file
        let current_file = self.current_file?;

        // Search all abstracts for the one matching our symbol
        for abstract_def in &current_file.abstracts {
            if abstract_def.symbol_id != abstract_symbol {
                continue;
            }

            // Found the abstract, now search for a method with @:arrayAccess metadata
            for method in &abstract_def.methods {
                // A bodyless declaration cannot be called unless its `@:native`
                // sibling implements it; otherwise array semantics stay.
                if method.metadata.is_array_access && method.body.is_empty() {
                    if self.string_interner.get(method.name) == Some(method_name) {
                        if let Some(implementation) =
                            self.native_implementation(abstract_def, method.name)
                        {
                            return Some((implementation, abstract_symbol));
                        }
                    }
                    continue;
                }
                if method.metadata.is_array_access && !method.body.is_empty() {
                    // Check if the method name matches what we're looking for
                    if let Some(name_str) = self.string_interner.get(method.name) {
                        if name_str == method_name {
                            debug!(
                                "DEBUG: Matched array access '{}' to method {} on abstract '{}'",
                                method_name,
                                name_str,
                                self.string_interner
                                    .get(abstract_def.name)
                                    .unwrap_or("<unknown>")
                            );
                            return Some((method.symbol_id, abstract_symbol));
                        }
                    }
                }
            }
            // Any other name: a read takes one index, a write two, before
            // any trailing optional parameters.
            let arity = if method_name == "set" { 2 } else { 1 };
            let candidates: Vec<&TypedFunction> = abstract_def
                .methods
                .iter()
                .filter(|m| {
                    m.metadata.is_array_access
                        && !m.body.is_empty()
                        && !m.is_static
                        && (m.parameters.len() == arity || Self::takes_explicit_arguments(m, arity))
                })
                .collect();
            if let Some(method) = Self::preferred_operator_method(&candidates, |_| arity) {
                return Some((method.symbol_id, abstract_symbol));
            }
        }

        // An imported abstract: its `@:arrayAccess` methods are flagged on
        // their symbols; a read takes one index, a write two.
        if current_file
            .abstracts
            .iter()
            .any(|a| a.symbol_id == abstract_symbol)
        {
            return None;
        }
        let arity = if method_name == "set" { 2 } else { 1 };
        let scope = self.symbol_table.get_symbol(abstract_symbol)?.scope_id;
        let table = self.type_table.borrow();
        self.symbol_table
            .symbols_in_scope(scope)
            .into_iter()
            .find(|s| {
                s.kind == crate::tast::SymbolKind::Function
                    && s.flags
                        .contains(crate::tast::symbols::SymbolFlags::ARRAY_ACCESS)
                    && matches!(
                        table.get(s.type_id).map(|t| &t.kind),
                        Some(TypeKind::Function { params, .. }) if params.len() == arity
                            || (params.len() == arity + 1
                                && params.last().is_some_and(|p| {
                                    crate::tast::type_resolution::is_pos_infos(
                                        &table,
                                        self.symbol_table,
                                        self.string_interner,
                                        *p,
                                    )
                                }))
                    )
            })
            .map(|s| (s.id, abstract_symbol))
    }

    /// Whether an expression needs ordinary lowering to preserve its scope
    /// or constructor semantics.
    ///
    /// Inlining rewrites parameter references by walking the tree; a lambda's
    /// body is not walked, so anything it captures would be left pointing at
    /// the inlined-away function's scope.
    fn requires_scoped_lowering(expr: &TypedExpression) -> bool {
        use crate::tast::node::TypedExpressionKind as K;
        match &expr.kind {
            K::FunctionLiteral { .. } => true,
            // New must pass through ordinary lowering: abstract constructors
            // compute their underlying value there. The expression substitution
            // path emits a raw HIR New and loses that constructor body.
            K::New { .. } => true,
            K::MethodCall {
                receiver,
                arguments,
                ..
            } => {
                Self::requires_scoped_lowering(receiver)
                    || arguments.iter().any(Self::requires_scoped_lowering)
            }
            K::StaticMethodCall { arguments, .. } | K::FunctionCall { arguments, .. } => {
                arguments.iter().any(Self::requires_scoped_lowering)
            }
            K::BinaryOp { left, right, .. } => {
                Self::requires_scoped_lowering(left) || Self::requires_scoped_lowering(right)
            }
            K::UnaryOp { operand, .. } => Self::requires_scoped_lowering(operand),
            K::Cast { expression, .. } => Self::requires_scoped_lowering(expression),
            K::FieldAccess { object, .. } => Self::requires_scoped_lowering(object),
            K::ArrayLiteral { elements, .. } => elements.iter().any(Self::requires_scoped_lowering),
            _ => false,
        }
    }

    fn try_inline_static_abstract_method(
        &mut self,
        class_symbol: SymbolId,
        method_symbol: SymbolId,
        arguments: &[TypedExpression],
        result_type: TypeId,
        source_location: SourceLocation,
    ) -> Option<HirExpr> {
        let current_file = self.current_file?;

        let method_name = self
            .symbol_table
            .get_symbol(method_symbol)
            .map(|s| s.name)?;

        // Find the abstract and method
        let mut found_method: Option<&crate::tast::node::TypedFunction> = None;
        for abstract_def in &current_file.abstracts {
            if abstract_def.symbol_id != class_symbol {
                // Also try matching by name
                let abs_sym_match = self
                    .symbol_table
                    .get_symbol(abstract_def.symbol_id)
                    .and_then(|s| {
                        self.symbol_table
                            .get_symbol(class_symbol)
                            .map(|c| s.name == c.name)
                    })
                    .unwrap_or(false);
                if !abs_sym_match {
                    continue;
                }
            }
            if let Some(method) = abstract_def
                .methods
                .iter()
                .find(|m| m.symbol_id == method_symbol || m.name == method_name)
            {
                if method.is_static {
                    found_method = Some(method);
                    break;
                }
            }
        }

        let method = found_method?;

        // Recursion guard. A self-recursive (or mutually-recursive) static
        // abstract method — e.g. `haxe.CallStack.equalItems` / `itemToString`,
        // which call themselves on the nested `StackItem.FilePos` argument —
        // must NOT be inlined into itself, or `try_inline_static_abstract_method`
        // expands forever and overflows the compiler stack (the whole abstract is
        // lowered on import, so this fired even when the methods were unused).
        // If the method is already on the inline stack, bail (`None`) so the call
        // is lowered as an ordinary recursive call instead.
        thread_local! {
            static INLINING_STATIC_ABSTRACT: std::cell::RefCell<std::collections::HashSet<SymbolId>> =
                std::cell::RefCell::new(std::collections::HashSet::new());
        }
        if INLINING_STATIC_ABSTRACT.with(|s| s.borrow().contains(&method_symbol)) {
            return None;
        }
        struct InlineGuard(SymbolId);
        impl Drop for InlineGuard {
            fn drop(&mut self) {
                INLINING_STATIC_ABSTRACT.with(|s| {
                    s.borrow_mut().remove(&self.0);
                });
            }
        }
        INLINING_STATIC_ABSTRACT.with(|s| {
            s.borrow_mut().insert(method_symbol);
        });
        let _inline_guard = InlineGuard(method_symbol);

        // Build parameter mapping
        let lowered_arguments: Vec<HirExpr> = arguments
            .iter()
            .map(|arg| self.lower_expression(arg))
            .collect();
        let mut param_map: BTreeMap<SymbolId, HirExpr> = BTreeMap::new();
        if method.parameters.len() == arguments.len() {
            for (param, lowered_arg) in method.parameters.iter().zip(lowered_arguments) {
                let arg = self.coerce_parameter_argument(
                    lowered_arg,
                    param.param_type,
                    source_location,
                    false,
                );
                param_map.insert(param.symbol_id, arg);
            }
        }

        // Extract single return expression
        let return_expr = if method.body.len() == 1 {
            match method.body.first() {
                Some(TypedStatement::Return {
                    value: Some(expr), ..
                }) => Some(expr),
                Some(TypedStatement::Expression { expression, .. }) => {
                    if let TypedExpressionKind::Block { statements, .. } = &expression.kind {
                        if statements.len() == 1 {
                            if let TypedStatement::Return {
                                value: Some(expr), ..
                            } = &statements[0]
                            {
                                Some(expr)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        // A lambda in the body cannot come along: `inline_expression_deep`
        // substitutes parameters by rewriting the expression tree, and a
        // FunctionLiteral is not one of the kinds it rewrites -- it falls
        // through to an ordinary lowering, which builds the closure in the
        // CALLER's scope while its capture list still names the CALLEE's
        // parameter. `@:from static ofConst<T>(c:T) return new Lazy(function()
        // return c)` inlined into `main` that way, and `c` resolved to nothing
        // there ("Captured variable `c` not found in scope"). Lower the call
        // for real instead; the parameter then exists where the closure looks
        // for it.
        if return_expr.is_some_and(Self::requires_scoped_lowering) {
            return None;
        }

        if let Some(return_expr) = return_expr {
            // A body the inliner cannot substitute through is called instead.
            if !self.inline_safe(return_expr, &param_map) {
                return None;
            }
            // Use a dummy this_replacement (not used for static methods)
            let dummy_this = HirExpr::new(
                HirExprKind::Null,
                result_type,
                self.current_lifetime,
                source_location,
            );
            let mut inlined =
                self.inline_expression_deep(return_expr, &dummy_this, &param_map, result_type);
            // An untyped `cast` in the body leaves the underlying's type; the
            // value is still the abstract the call returns.
            if let Some(returned) = self
                .abstract_symbol_of(result_type)
                .and_then(|symbol| self.abstract_declaration(symbol))
                .and_then(|declaration| declaration.underlying_type)
                && returned == inlined.ty
            {
                inlined.ty = result_type;
            }
            return Some(inlined);
        }

        None
    }

    /// Try to inline an abstract type method call
    /// Returns Some(inlined_expr) if successful, None otherwise
    /// `new SomeAbstract(args)` replaced by the value its constructor computes.
    ///
    /// An abstract constructor exists to assign `this`, and MIR lowers the whole
    /// construction as a "value wrap" that returns args[0] without running the
    /// body at all. That is right for the canonical `new(f) this = f;` and wrong
    /// for every constructor that does work: `new(f) this = f * 2` silently
    /// yielded f, so validation, normalisation and unit conversion were all
    /// skipped without a word.
    ///
    /// Only a body that is a single assignment to `this` is expanded. A body
    /// with control flow -- `if (x < 0) this = 0 else this = x` -- cannot be
    /// expressed here, because HIR has no conditional EXPRESSION to hold it, and
    /// falls through to the old behaviour rather than being half-translated.
    fn try_expand_abstract_constructor(
        &mut self,
        class_type: TypeId,
        arguments: &[TypedExpression],
        result_type: TypeId,
    ) -> Option<HirExpr> {
        if !matches!(
            self.type_table.borrow().get(class_type).map(|t| &t.kind),
            Some(TypeKind::Abstract { .. })
        ) {
            return None;
        }
        let arguments: Vec<_> = arguments
            .iter()
            .map(|arg| self.lower_expression(arg))
            .collect();
        self.expand_abstract_constructor_with_args(class_type, &arguments, result_type)
    }

    /// `new A(args)` on an abstract whose constructor body is not a single
    /// `this = e`: a call to the constructor lowered as a method, with a zero
    /// of the underlying type in the receiver slot. Overloads pick by arity.
    fn call_abstract_constructor(
        &mut self,
        class_type: TypeId,
        arguments: &[TypedExpression],
        result_type: TypeId,
        location: SourceLocation,
    ) -> Option<HirExpr> {
        self.call_abstract_constructor_with(
            class_type,
            arguments.len(),
            result_type,
            location,
            |this| arguments.iter().map(|a| this.lower_expression(a)).collect(),
        )
    }

    /// `call_abstract_constructor` with arguments lowered by `lower_args` once
    /// the constructor is found.
    fn call_abstract_constructor_with(
        &mut self,
        class_type: TypeId,
        arity: usize,
        result_type: TypeId,
        location: SourceLocation,
        lower_args: impl FnOnce(&mut Self) -> Vec<HirExpr>,
    ) -> Option<HirExpr> {
        use crate::tast::core::TypeKind;
        let current_file = self.current_file?;
        let (symbol_id, underlying, type_args) = {
            let table = self.type_table.borrow();
            // `new VI(n)` through `typedef VI = Vector<Int>` is the abstract's
            // constructor as much as `new Vector<Int>(n)` is.
            let mut ty = class_type;
            for _ in 0..4 {
                match table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    type_args,
                }) => (*symbol_id, *underlying, type_args.clone()),
                _ => return None,
            }
        };
        // The instance's arguments, so `new Vector<Int>(n)` specializes the
        // constructor for Int rather than for the erased slot it is handed.
        let type_args: Vec<TypeId> = {
            let table = self.type_table.borrow();
            type_args
                .into_iter()
                .filter(|t| {
                    !matches!(
                        table.get(*t).map(|i| &i.kind),
                        Some(TypeKind::TypeParameter { .. })
                    )
                })
                .collect()
        };
        // This file's abstract, else an imported one through the shared
        // symbol table: `new_<arity>` names an overload, `new` the first.
        let (ctor_symbol, underlying) = match current_file
            .abstracts
            .iter()
            .find(|a| a.symbol_id == symbol_id)
        {
            Some(abstract_def) => {
                let bodied = || {
                    abstract_def
                        .constructors
                        .iter()
                        .filter(|c| !c.body.is_empty())
                };
                let ctor = bodied()
                    .find(|c| c.parameters.len() == arity)
                    .or_else(|| bodied().find(|c| c.parameters.len() >= arity))?;
                (ctor.symbol_id, underlying.or(abstract_def.underlying_type)?)
            }
            None => {
                let scope = self.symbol_table.get_symbol(symbol_id)?.scope_id;
                let by_arity = self.string_interner.intern(&format!("new_{}", arity));
                let plain = self.string_interner.intern("new");
                // The abstract's own `new`: the scope also holds the other
                // types of its module, and their constructors.
                let abstract_qn = self
                    .symbol_table
                    .get_symbol(symbol_id)
                    .and_then(|s| s.qualified_name)
                    .and_then(|q| self.string_interner.get(q))
                    .map(str::to_string);
                let owned = |name: InternedString| {
                    // The abstract's name may lack its package; its members' do not.
                    let want = format!(
                        ".{}.{}",
                        abstract_qn.as_ref()?,
                        self.string_interner.get(name)?
                    );
                    self.symbol_table
                        .symbols_in_scope(scope)
                        .into_iter()
                        .find(|s| {
                            s.kind == crate::tast::SymbolKind::Function
                                && s.qualified_name
                                    .and_then(|q| self.string_interner.get(q))
                                    .is_some_and(|q| format!(".{q}").ends_with(&want))
                        })
                        .map(|s| s.id)
                };
                let function = |name| {
                    self.symbol_table
                        .lookup_symbol(scope, name)
                        .filter(|s| s.kind == crate::tast::SymbolKind::Function)
                        .map(|s| s.id)
                };
                let ctor = function(by_arity)
                    .or_else(|| owned(plain))
                    .or_else(|| function(plain))?;
                let underlying = underlying.or_else(|| {
                    self.type_table
                        .borrow()
                        .resolve_abstract_underlying(symbol_id)
                })?;
                (ctor, underlying)
            }
        };
        let zero = {
            let table = self.type_table.borrow();
            match table.get(underlying).map(|t| &t.kind) {
                Some(TypeKind::Int) => HirExprKind::Literal(HirLiteral::Int(0)),
                Some(TypeKind::Float) => HirExprKind::Literal(HirLiteral::Float(0.0)),
                Some(TypeKind::Bool) => HirExprKind::Literal(HirLiteral::Bool(false)),
                _ => HirExprKind::Null,
            }
        };
        let mut args = vec![HirExpr::new(
            zero,
            underlying,
            self.current_lifetime,
            location,
        )];
        args.extend(lower_args(self));
        Some(HirExpr::new(
            HirExprKind::Call {
                target: CallTarget::Method {
                    method: ctor_symbol,
                },
                callee: Box::new(HirExpr::new(
                    HirExprKind::Variable {
                        symbol: ctor_symbol,
                        capture_mode: None,
                    },
                    result_type,
                    self.current_lifetime,
                    location,
                )),
                type_args,
                args,
                is_method: true,
            },
            result_type,
            self.current_lifetime,
            location,
        ))
    }

    fn expand_abstract_constructor_with_args(
        &mut self,
        class_type: TypeId,
        arguments: &[HirExpr],
        result_type: TypeId,
    ) -> Option<HirExpr> {
        let current_file = self.current_file?;
        let symbol_id = {
            let table = self.type_table.borrow();
            match table.get(class_type).map(|t| &t.kind) {
                Some(crate::tast::core::TypeKind::Abstract { symbol_id, .. }) => *symbol_id,
                _ => return None,
            }
        };

        let abstract_def = current_file
            .abstracts
            .iter()
            .find(|a| a.symbol_id == symbol_id)?;
        let ctor = abstract_def.constructors.first()?;

        // Through one level of Block wrapping, as with method bodies.
        let mut body: &[TypedStatement] = &ctor.body;
        if body.len() == 1 {
            if let TypedStatement::Expression { expression, .. } = &body[0] {
                if let TypedExpressionKind::Block { statements, .. } = &expression.kind {
                    body = statements;
                }
            }
        }
        if body.len() != 1 {
            return None;
        }
        let is_this = |e: &TypedExpression| matches!(&e.kind, TypedExpressionKind::This { .. });
        let value = match &body[0] {
            TypedStatement::Assignment { target, value, .. } if is_this(target) => value,
            TypedStatement::Expression { expression, .. } => match &expression.kind {
                TypedExpressionKind::BinaryOp {
                    left,
                    operator: crate::tast::node::BinaryOperator::Assign,
                    right,
                } if is_this(left) => right,
                _ => return None,
            },
            _ => return None,
        };

        if ctor.parameters.len() != arguments.len() {
            return None;
        }
        let mut param_map: BTreeMap<SymbolId, HirExpr> = BTreeMap::new();
        for (param, arg) in ctor.parameters.iter().zip(arguments.iter()) {
            let coerced = self.coerce_parameter_argument(
                arg.clone(),
                param.param_type,
                arg.source_location,
                true,
            );
            param_map.insert(param.symbol_id, coerced);
        }

        // The body computes the UNDERLYING value, not the abstract: `this = f * 2`
        // is float arithmetic. Handing the abstract's own TypeId down as the
        // expected type retypes the multiply as the abstract and the result reads
        // back as a bit pattern.
        let underlying = {
            use crate::tast::core::TypeKind;
            let table = self.type_table.borrow();
            match table.get(class_type).map(|t| &t.kind) {
                Some(TypeKind::Abstract {
                    underlying: Some(u),
                    ..
                }) => *u,
                _ => result_type,
            }
        };

        // `this` has no value yet inside a constructor -- it is what the body is
        // computing -- so a body that READS it is not something to expand. Its
        // type is the instance, whose arguments bind the body's type parameters.
        let placeholder = HirExpr {
            bypass_accessors: false,
            kind: HirExprKind::Literal(HirLiteral::Int(0)),
            ty: class_type,
            lifetime: crate::tast::LifetimeId::invalid(),
            source_location: SourceLocation::unknown(),
        };
        let stores_box = {
            let table = self.type_table.borrow();
            let is_dynamic =
                |ty: TypeId| matches!(table.get(ty).map(|t| &t.kind), Some(TypeKind::Dynamic));
            is_dynamic(underlying) && !is_dynamic(value.expr_type)
        };
        let computed = if stores_box {
            // An abstract over Dynamic holds a box: build the value as itself,
            // then convert it through the abstract.
            let computed =
                self.inline_expression_deep(value, &placeholder, &param_map, value.expr_type);
            HirExpr::new(
                HirExprKind::Cast {
                    expr: Box::new(computed),
                    target: class_type,
                    is_safe: true,
                    is_checked: false,
                },
                class_type,
                self.current_lifetime,
                value.source_location,
            )
        } else {
            self.inline_expression_deep(value, &placeholder, &param_map, underlying)
        };
        // Compute with the underlying type, then expose the constructed abstract.
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(
                Vec::new(),
                computed,
                self.current_scope,
            )),
            result_type,
            self.current_lifetime,
            value.source_location,
        ))
    }

    fn is_type_parameter(&self, ty: TypeId) -> bool {
        matches!(
            self.type_table.borrow().get(ty).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. })
        )
    }

    fn try_inline_abstract_method(
        &mut self,
        receiver: &TypedExpression,
        method_symbol: SymbolId,
        arguments: &[TypedExpression],
        result_type: TypeId,
        source_location: SourceLocation,
    ) -> Option<HirExpr> {
        let completed = self.with_pos_infos(method_symbol, arguments, source_location);
        let arguments = completed.as_deref().unwrap_or(arguments);
        // Get the current file being processed
        if self.current_file.is_none() {
            return None;
        }
        let current_file = self.current_file?;

        // Try to find which abstract type (if any) contains this method
        // We search by method symbol OR by method name (as fallback for symbol mismatch)
        let method_name = if let Some(sym) = self.symbol_table.get_symbol(method_symbol) {
            sym.name
        } else {
            return None;
        };

        let mut found_abstract: Option<&crate::tast::node::TypedAbstract> = None;
        let mut found_method: Option<&crate::tast::node::TypedFunction> = None;

        // The receiver's own abstract, for the by-name fallback: a class
        // method and an unrelated abstract's method may share a name. A
        // receiver typed as some other named type never inlines by name; one
        // whose type decayed (an operator result read as its underlying) may.
        let (receiver_abstract, receiver_is_named) = {
            let table = self.type_table.borrow();
            let mut ty = receiver.expr_type;
            for _ in 0..16 {
                match table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract { symbol_id, .. }) => (Some(*symbol_id), true),
                // A String's methods are String's own, whatever an abstract
                // over String in this file declares under the same name.
                Some(
                    TypeKind::Class { .. }
                    | TypeKind::Interface { .. }
                    | TypeKind::Enum { .. }
                    | TypeKind::Anonymous { .. }
                    | TypeKind::String,
                ) => (None, true),
                _ => (None, false),
            }
        };
        for abstract_def in &current_file.abstracts {
            // Try to find method by symbol ID first
            if let Some(method) = abstract_def
                .methods
                .iter()
                .find(|m| m.symbol_id == method_symbol)
            {
                found_abstract = Some(abstract_def);
                found_method = Some(method);
                break;
            }
            // Fallback: match by name, on the receiver's abstract only
            if receiver_abstract == Some(abstract_def.symbol_id) || !receiver_is_named {
                if let Some(method) = abstract_def.methods.iter().find(|m| m.name == method_name) {
                    found_abstract = Some(abstract_def);
                    found_method = Some(method);
                    break;
                }
            }
        }

        let mut imported = false;
        if found_method.is_none() {
            if let Some(declaration) =
                receiver_abstract.and_then(|s| self.imported_abstracts.get(&s))
            {
                if let Some(method) = declaration.methods.iter().find(|m| {
                    m.symbol_id == method_symbol
                        && self
                            .symbol_table
                            .get_symbol(m.symbol_id)
                            .is_some_and(|s| s.is_inline())
                }) {
                    found_abstract = Some(declaration);
                    found_method = Some(method);
                    imported = true;
                }
            }
        }

        if found_abstract.is_none() || found_method.is_none() {
            return None; // Not an abstract method
        }

        let abstract_def = found_abstract.unwrap();
        let method = found_method.unwrap();

        if let Some(inlined) = self.inline_abstract_statements(
            method,
            receiver,
            arguments,
            result_type,
            source_location,
            imported,
        ) {
            return Some(inlined);
        }
        let writes_this = method.body.iter().any(Self::statement_writes_this)
            || matches!(method.body.as_slice(), [TypedStatement::Expression { expression, .. }]
                if matches!(&expression.kind, TypedExpressionKind::Block { statements, .. }
                    if statements.iter().any(Self::statement_writes_this)));
        if imported
            && !writes_this
            && !matches!(
                self.string_interner.get(method.name),
                Some("hasNext" | "next")
            )
        {
            return None;
        }

        // Found the abstract method — try to inline it

        // Inline the method body
        // Build a parameter mapping: parameter symbols -> argument expressions (already lowered to HIR)
        let lowered_arguments: Vec<HirExpr> = arguments
            .iter()
            .map(|arg| self.lower_expression(arg))
            .collect();

        let mut param_map: BTreeMap<SymbolId, HirExpr> = BTreeMap::new();

        // Map parameters to arguments. Trailing optional parameters the call
        // leaves out take their default, or null.
        let omits_optional = method.parameters.len() > arguments.len()
            && method.parameters[arguments.len()..]
                .iter()
                .all(|p| p.is_optional || p.default_value.is_some());
        if method.parameters.len() == arguments.len() || omits_optional {
            let mut lowered_arguments = lowered_arguments.into_iter();
            for param in &method.parameters {
                let lowered_arg = match lowered_arguments.next() {
                    Some(arg) => arg,
                    None => match &param.default_value {
                        Some(default) => self.lower_expression(default),
                        None => self.make_null_literal(),
                    },
                };
                let arg = self.coerce_parameter_argument(
                    lowered_arg,
                    param.param_type,
                    source_location,
                    false,
                );
                param_map.insert(param.symbol_id, arg);
            }
        }

        // Lower the receiver once
        let lowered_receiver = self.lower_expression(receiver);
        let lowered_receiver = self.abstract_inline_receiver(lowered_receiver, writes_this);

        // Extract the return expression from the method body.
        // The body may be structured as:
        //   1. Direct: [Return { value: Some(expr) }]
        //   2. Wrapped: [Expression { Block { [Return { value: Some(expr) }] } }]
        // The second form is common when the parser wraps method bodies in a Block.
        let return_expr = if method.body.len() == 1 {
            match method.body.first() {
                Some(TypedStatement::Return {
                    value: Some(expr), ..
                }) => Some(expr),
                Some(TypedStatement::Expression { expression, .. }) => {
                    match &expression.kind {
                        // Unwrap Expression(Block([Return(...)]))
                        TypedExpressionKind::Block { statements, .. } => {
                            if let [
                                TypedStatement::Return {
                                    value: Some(expr), ..
                                },
                            ] = statements.as_slice()
                            {
                                Some(expr)
                            } else {
                                None
                            }
                        }
                        // `function read(i) return this[i];` carries the
                        // return as an expression.
                        TypedExpressionKind::Return { value: Some(expr) } => Some(expr.as_ref()),
                        _ => None,
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(return_expr) = return_expr {
            // A body the inliner cannot substitute through is called instead.
            if !self.inline_safe(return_expr, &param_map) {
                return None;
            }
            let inlined = self.inline_expression_deep(
                return_expr,
                &lowered_receiver,
                &param_map,
                result_type,
            );
            return Some(inlined);
        }

        // For more complex methods, we'd need to:
        // 1. Create a block scope
        // 2. Lower all statements
        // 3. Replace `this` and parameter references
        // For now, fall back to regular method call
        None
    }

    /// Inline generic static operators at their concrete operand types.
    fn try_inline_generic_static_operator(
        &mut self,
        owner: SymbolId,
        method: SymbolId,
        arguments: &[TypedExpression],
        result_type: TypeId,
        source_location: SourceLocation,
    ) -> Option<HirExpr> {
        let declaration = self
            .current_file?
            .abstracts
            .iter()
            .find(|a| a.symbol_id == owner)
            .or_else(|| self.imported_abstracts.get(&owner).copied())?;
        let method = declaration.methods.iter().find(|m| m.symbol_id == method)?;
        if method.type_parameters.is_empty()
            || !self.symbol_table.get_symbol(method.symbol_id)?.is_inline()
            || method.parameters.len() != arguments.len()
        {
            return None;
        }
        let mut body = method.body.as_slice();
        while let [TypedStatement::Expression { expression, .. }] = body {
            if let TypedExpressionKind::Block { statements, .. } = &expression.kind {
                body = statements;
            } else {
                break;
            }
        }
        let result = match body {
            [
                TypedStatement::Return {
                    value: Some(value), ..
                },
            ] => value,
            [TypedStatement::Expression { expression, .. }] => {
                if let TypedExpressionKind::Return { value: Some(value) } = &expression.kind {
                    value
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let mut bindings: BTreeMap<_, _> = method
            .parameters
            .iter()
            .map(|p| (p.symbol_id, self.make_null_literal()))
            .collect();
        if !self.inline_safe(result, &bindings) {
            return None;
        }
        let mut statements = Vec::new();
        for (parameter, argument) in method.parameters.iter().zip(arguments) {
            let value = self.lower_expression(argument);
            let value =
                self.coerce_parameter_argument(value, parameter.param_type, source_location, false);
            let value = self.bind_hir_operand(value, &mut statements);
            bindings.insert(parameter.symbol_id, value);
        }
        let this = self.make_null_literal();
        let result = self.inline_expression_deep(result, &this, &bindings, result_type);
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock::with_expr(statements, result, self.current_scope)),
            result_type,
            self.current_lifetime,
            source_location,
        ))
    }

    /// Whether an abstract method statement assigns, increments or decrements
    /// `this`, directly or as the value it returns.
    fn statement_writes_this(statement: &TypedStatement) -> bool {
        match statement {
            TypedStatement::Assignment { target, .. } => {
                matches!(target.kind, TypedExpressionKind::This { .. })
            }
            TypedStatement::Expression { expression, .. } => {
                Self::expression_writes_this(expression)
            }
            TypedStatement::Return {
                value: Some(value), ..
            } => Self::expression_writes_this(value),
            TypedStatement::Block { statements, .. } => {
                statements.iter().any(Self::statement_writes_this)
            }
            _ => false,
        }
    }

    fn expression_writes_this(expression: &TypedExpression) -> bool {
        let is_this = |e: &TypedExpression| matches!(e.kind, TypedExpressionKind::This { .. });
        match &expression.kind {
            TypedExpressionKind::BinaryOp { left, operator, .. } => {
                is_this(left)
                    && (*operator == BinaryOperator::Assign
                        || Self::compound_assignment_operator(operator).is_some())
            }
            TypedExpressionKind::UnaryOp { operand, operator } => {
                is_this(operand)
                    && matches!(
                        operator,
                        UnaryOperator::PreInc
                            | UnaryOperator::PostInc
                            | UnaryOperator::PreDec
                            | UnaryOperator::PostDec
                    )
            }
            TypedExpressionKind::Return { value: Some(value) } => {
                Self::expression_writes_this(value)
            }
            TypedExpressionKind::Block { statements, .. } => {
                statements.iter().any(Self::statement_writes_this)
            }
            _ => false,
        }
    }

    /// The receiver an inlined abstract body substitutes for `this`. Inside the
    /// abstract's own methods `this` is the variable bound to symbol 0, so a
    /// body that writes `this` rebinds it rather than a copy.
    fn abstract_inline_receiver(&self, receiver: HirExpr, writes_this: bool) -> HirExpr {
        let is_this = matches!(receiver.kind, HirExprKind::This)
            || matches!(&receiver.kind, HirExprKind::Variable { symbol, .. }
                if self.symbol_table.get_symbol(*symbol)
                    .is_some_and(|s| self.string_interner.get(s.name) == Some("this")));
        if writes_this && is_this {
            HirExpr {
                kind: HirExprKind::Variable {
                    symbol: SymbolId::from_raw(0),
                    capture_mode: None,
                },
                ..receiver
            }
        } else {
            receiver
        }
    }

    /// Expand a straight-line inline body with fresh locals and a trailing value.
    /// Substituting the receiver keeps writes to `this` on the caller's lvalue.
    fn inline_abstract_statements(
        &mut self,
        method: &TypedFunction,
        receiver: &TypedExpression,
        arguments: &[TypedExpression],
        result_type: TypeId,
        source_location: SourceLocation,
        require_receiver_write: bool,
    ) -> Option<HirExpr> {
        if !self.symbol_table.get_symbol(method.symbol_id)?.is_inline()
            || method.parameters.len() != arguments.len()
        {
            return None;
        }
        let mut body = method.body.as_slice();
        while let [TypedStatement::Expression { expression, .. }] = body {
            if let TypedExpressionKind::Block { statements, .. } = &expression.kind {
                body = statements;
            } else {
                break;
            }
        }
        if body.is_empty() {
            return None;
        }
        if require_receiver_write && !body.iter().any(Self::statement_writes_this) {
            return None;
        }
        // Single value returns retain the expression inliner's type handling.
        if matches!(body, [TypedStatement::Return { value: Some(_), .. }])
            || matches!(body, [TypedStatement::Expression { expression, .. }]
                if matches!(expression.kind, TypedExpressionKind::Return { value: Some(_) }))
        {
            return None;
        }
        let returns_value = matches!(
            body.last(),
            Some(TypedStatement::Return { value: Some(_), .. })
        ) || matches!(body.last(), Some(TypedStatement::Expression { expression, .. })
                if matches!(expression.kind, TypedExpressionKind::Return { value: Some(_) }));
        if !returns_value && method.return_type != self.get_void_type() {
            return None;
        }
        let mut bindings = BTreeMap::new();
        for parameter in &method.parameters {
            bindings.insert(parameter.symbol_id, self.make_null_literal());
        }
        for statement in body {
            if let TypedStatement::VarDeclaration { symbol_id, .. } = statement {
                bindings.insert(*symbol_id, self.make_null_literal());
            }
        }
        for (index, statement) in body.iter().enumerate() {
            let last = index + 1 == body.len();
            let safe = match statement {
                TypedStatement::VarDeclaration { initializer, .. } => initializer
                    .as_ref()
                    .is_none_or(|e| self.inline_safe(e, &bindings)),
                TypedStatement::Assignment { target, value, .. } => {
                    self.inline_safe(target, &bindings) && self.inline_safe(value, &bindings)
                }
                TypedStatement::Expression { expression, .. } => match &expression.kind {
                    TypedExpressionKind::Return { value } => {
                        last && value
                            .as_ref()
                            .is_none_or(|e| self.inline_safe(e, &bindings))
                    }
                    _ => self.inline_safe(expression, &bindings),
                },
                TypedStatement::Return { value, .. } => {
                    last && value
                        .as_ref()
                        .is_none_or(|e| self.inline_safe(e, &bindings))
                }
                _ => false,
            };
            if !safe {
                return None;
            }
        }
        let mut statements = Vec::new();
        let lowered_receiver = self.lower_expression(receiver);
        let lowered_receiver = self.abstract_inline_receiver(
            lowered_receiver,
            body.iter().any(Self::statement_writes_this),
        );
        let this = if matches!(
            lowered_receiver.kind,
            HirExprKind::Variable { .. } | HirExprKind::Field { .. } | HirExprKind::Index { .. }
        ) {
            lowered_receiver
        } else {
            self.bind_hir_operand(lowered_receiver, &mut statements)
        };
        bindings.clear();
        for (parameter, argument) in method.parameters.iter().zip(arguments) {
            let value = self.lower_expression(argument);
            let value =
                self.coerce_parameter_argument(value, parameter.param_type, source_location, false);
            let value = self.bind_hir_operand(value, &mut statements);
            bindings.insert(parameter.symbol_id, value);
        }
        let mut result = None;
        for statement in body {
            match statement {
                TypedStatement::VarDeclaration {
                    symbol_id,
                    var_type,
                    initializer,
                    mutability,
                    ..
                } => {
                    let init = initializer
                        .as_ref()
                        .map(|e| self.inline_expression_deep(e, &this, &bindings, *var_type));
                    let (name, symbol) = self.gen_temp_var();
                    statements.push(HirStatement::Let {
                        pattern: HirPattern::Variable { name, symbol },
                        type_hint: Some(*var_type),
                        init,
                        is_mutable: matches!(mutability, crate::tast::Mutability::Mutable),
                    });
                    bindings.insert(
                        *symbol_id,
                        HirExpr::new(
                            HirExprKind::Variable {
                                symbol,
                                capture_mode: None,
                            },
                            *var_type,
                            self.current_lifetime,
                            source_location,
                        ),
                    );
                }
                TypedStatement::Assignment { target, value, .. } => {
                    let target =
                        self.inline_expression_deep(target, &this, &bindings, target.expr_type);
                    let lhs = match target.kind {
                        HirExprKind::Variable { symbol, .. } => HirLValue::Variable(symbol),
                        HirExprKind::Field { object, field } => HirLValue::Field { object, field },
                        HirExprKind::Index { object, index } => HirLValue::Index { object, index },
                        _ => return None,
                    };
                    let rhs = self.inline_expression_deep(value, &this, &bindings, value.expr_type);
                    statements.push(HirStatement::Assign { lhs, rhs, op: None });
                }
                TypedStatement::Return { value, .. } => {
                    result = value
                        .as_ref()
                        .map(|e| self.inline_expression_deep(e, &this, &bindings, result_type));
                }
                TypedStatement::Expression { expression, .. } => {
                    if let TypedExpressionKind::Return { value } = &expression.kind {
                        result = value
                            .as_ref()
                            .map(|e| self.inline_expression_deep(e, &this, &bindings, result_type));
                    } else {
                        let expression = self.inline_expression_deep(
                            expression,
                            &this,
                            &bindings,
                            expression.expr_type,
                        );
                        statements.push(HirStatement::Expr(expression));
                    }
                }
                _ => unreachable!(),
            }
        }
        Some(HirExpr::new(
            HirExprKind::Block(HirBlock {
                statements,
                expr: result.map(Box::new),
                scope: self.current_scope,
            }),
            result_type,
            self.current_lifetime,
            source_location,
        ))
    }

    /// Keep an abstract iterator in a local so inlined `next()` can update it.
    /// Both protocol methods must inline before the loop can take this path.
    fn inline_abstract_for_in(
        &mut self,
        pattern: &HirPattern,
        iterable: &TypedExpression,
        mut body: HirBlock,
    ) -> Option<HirStatement> {
        if !matches!(pattern, HirPattern::Variable { .. }) {
            return None;
        }
        let abstract_symbol = {
            let table = self.type_table.borrow();
            let mut ty = iterable.expr_type;
            let mut symbol = None;
            for _ in 0..16 {
                match table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    Some(TypeKind::Abstract { symbol_id, .. }) => {
                        symbol = Some(*symbol_id);
                        break;
                    }
                    _ => break,
                }
            }
            symbol?
        };
        let declaration = self
            .current_file?
            .abstracts
            .iter()
            .find(|a| a.symbol_id == abstract_symbol)
            .or_else(|| self.imported_abstracts.get(&abstract_symbol).copied())?;
        let method = |name| {
            declaration.methods.iter().find(|m| {
                self.string_interner.get(m.name) == Some(name)
                    && self
                        .symbol_table
                        .get_symbol(m.symbol_id)
                        .is_some_and(|s| s.is_inline())
            })
        };
        let has_next = method("hasNext")?;
        let next = method("next")?;
        let (name, symbol) = self.gen_temp_var();
        let receiver = TypedExpression {
            kind: TypedExpressionKind::Variable { symbol_id: symbol },
            ..iterable.clone()
        };
        let condition = self.try_inline_abstract_method(
            &receiver,
            has_next.symbol_id,
            &[],
            self.get_bool_type(),
            iterable.source_location,
        )?;
        let value = self.try_inline_abstract_method(
            &receiver,
            next.symbol_id,
            &[],
            next.return_type,
            iterable.source_location,
        )?;
        body.statements.insert(
            0,
            HirStatement::Let {
                pattern: pattern.clone(),
                type_hint: Some(value.ty),
                init: Some(value),
                is_mutable: false,
            },
        );
        let init = self.lower_expression(iterable);
        Some(HirStatement::Expr(HirExpr::new(
            HirExprKind::Block(HirBlock::new(
                vec![
                    HirStatement::Let {
                        pattern: HirPattern::Variable { name, symbol },
                        type_hint: Some(iterable.expr_type),
                        init: Some(init),
                        is_mutable: true,
                    },
                    HirStatement::While {
                        label: None,
                        condition,
                        body,
                        continue_update: None,
                    },
                ],
                self.current_scope,
            )),
            self.get_void_type(),
            self.current_lifetime,
            iterable.source_location,
        )))
    }

    /// Whether `inline_expression_deep` substitutes `this` and every parameter
    /// in `expr`: a kind it lowers as-is must not mention them, or they are
    /// left unbound in the caller.
    fn inline_safe(&self, expr: &TypedExpression, params: &BTreeMap<SymbolId, HirExpr>) -> bool {
        let mentions = |e: &TypedExpression| {
            let mut refs = std::collections::BTreeMap::new();
            self.collect_var_refs_expr(e, &mut refs);
            refs.keys().any(|s| {
                *s == SymbolId::from_raw(0)
                    || params.contains_key(s)
                    || self
                        .symbol_table
                        .get_symbol(*s)
                        .is_some_and(|sym| self.string_interner.get(sym.name) == Some("this"))
            })
        };
        let all = |es: &[TypedExpression]| es.iter().all(|e| self.inline_safe(e, params));
        match &expr.kind {
            TypedExpressionKind::Return { .. }
            | TypedExpressionKind::Block { .. }
            | TypedExpressionKind::While { .. }
            | TypedExpressionKind::For { .. }
            | TypedExpressionKind::ForIn { .. }
            | TypedExpressionKind::Try { .. }
            | TypedExpressionKind::Break
            | TypedExpressionKind::Continue
            | TypedExpressionKind::VarDeclarationExpr { .. }
            | TypedExpressionKind::FinalDeclarationExpr { .. } => false,
            TypedExpressionKind::This { .. }
            | TypedExpressionKind::Literal { .. }
            | TypedExpressionKind::Variable { .. } => true,
            TypedExpressionKind::MethodCall {
                receiver,
                arguments,
                ..
            } => self.inline_safe(receiver, params) && all(arguments),
            // The inliner emits a plain binary; an `@:op` operator is a call.
            TypedExpressionKind::BinaryOp {
                left,
                right,
                operator,
            } => {
                self.inline_safe(left, params)
                    && self.inline_safe(right, params)
                    && !self.dispatches_operator_method(operator, left, right)
            }
            TypedExpressionKind::UnaryOp { operand, .. } => self.inline_safe(operand, params),
            TypedExpressionKind::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                self.inline_safe(condition, params)
                    && self.inline_safe(then_expr, params)
                    && else_expr
                        .as_ref()
                        .is_none_or(|e| self.inline_safe(e, params))
            }
            TypedExpressionKind::ObjectLiteral { fields, .. } => {
                fields.iter().all(|f| self.inline_safe(&f.value, params))
            }
            TypedExpressionKind::ArrayLiteral { elements } => all(elements),
            TypedExpressionKind::New { arguments, .. }
            | TypedExpressionKind::StaticMethodCall { arguments, .. } => all(arguments),
            TypedExpressionKind::Cast { expression, .. } => self.inline_safe(expression, params),
            TypedExpressionKind::ArrayAccess { array, index } => {
                self.inline_safe(array, params) && self.inline_safe(index, params)
            }
            TypedExpressionKind::StringInterpolation { parts } => parts.iter().all(|p| match p {
                StringInterpolationPart::Expression(e) => self.inline_safe(e, params),
                StringInterpolationPart::String(_) => true,
            }),
            TypedExpressionKind::FieldAccess { object, .. } => {
                let substituted = matches!(object.kind, TypedExpressionKind::This { .. })
                    || matches!(&object.kind, TypedExpressionKind::Variable { symbol_id }
                        if params.contains_key(symbol_id));
                substituted || !mentions(object)
            }
            TypedExpressionKind::Switch {
                discriminant,
                cases,
                default_case,
            } => {
                let statement_mentions = |stmt: &TypedStatement| {
                    let mut refs = std::collections::BTreeMap::new();
                    self.collect_var_refs_stmt(stmt, &mut refs);
                    refs.keys()
                        .any(|s| *s == SymbolId::from_raw(0) || params.contains_key(s))
                };
                // The inlined form tests `discriminant == value` per case: it
                // re-reads the discriminant and has no pattern binding, so
                // only single value cases over a plain read qualify.
                let plain_read = matches!(
                    discriminant.kind,
                    TypedExpressionKind::This { .. }
                        | TypedExpressionKind::Variable { .. }
                        | TypedExpressionKind::FieldAccess { .. }
                );
                plain_read
                    && self.inline_safe(discriminant, params)
                    && default_case
                        .as_ref()
                        .is_none_or(|d| self.inline_safe(d, params))
                    && cases.iter().all(|case| {
                        case.extra_case_values.is_empty()
                            && !matches!(
                                case.case_value.kind,
                                TypedExpressionKind::PatternPlaceholder { .. }
                            )
                            && case
                                .guard
                                .as_ref()
                                .is_none_or(|g| self.inline_safe(g, params))
                            && match &case.body {
                                TypedStatement::Return { .. } => false,
                                TypedStatement::Expression { expression, .. } => {
                                    self.inline_safe(expression, params)
                                }
                                other => !statement_mentions(other),
                            }
                    })
            }
            _ => !mentions(expr),
        }
    }

    /// Deeply inline an expression, replacing `this` and parameters with concrete HIR expressions
    /// The `expected_type` parameter is used to fix type information for expressions like `new Abstract(...)`
    /// which may have incorrect type IDs in the TAST.
    /// Keep the receiver's type arguments when an abstract body reads `this`
    /// as its underlying type, including nested types such as StringMap<T>.
    fn abstract_inline_type(&self, ty: TypeId, receiver: TypeId) -> TypeId {
        let bindings = {
            let table = self.type_table.borrow();
            let mut receiver = receiver;
            for _ in 0..16 {
                match table.get(receiver).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => receiver = *target_type,
                    _ => break,
                }
            }
            let Some(TypeKind::Abstract {
                symbol_id,
                type_args,
                ..
            }) = table.get(receiver).map(|t| &t.kind)
            else {
                return ty;
            };
            let Some(parameters) = self.symbol_table.get_class_type_params(*symbol_id) else {
                return ty;
            };
            parameters
                .iter()
                .zip(type_args)
                .filter_map(|(param, arg)| match table.get(*param).map(|t| &t.kind) {
                    Some(TypeKind::TypeParameter { symbol_id, .. }) => Some((*symbol_id, *arg)),
                    _ => None,
                })
                .collect::<BTreeMap<_, _>>()
        };
        self.bind_inline_type(ty, &bindings, 0)
    }

    fn bind_inline_type(
        &self,
        ty: TypeId,
        bindings: &BTreeMap<SymbolId, TypeId>,
        depth: usize,
    ) -> TypeId {
        if bindings.is_empty() || depth >= 32 {
            return ty;
        }
        let Some(mut kind) = self.type_table.borrow().get(ty).map(|t| t.kind.clone()) else {
            return ty;
        };
        let original = kind.clone();
        let sub = |ty| self.bind_inline_type(ty, bindings, depth + 1);
        match &mut kind {
            TypeKind::TypeParameter { symbol_id, .. } => {
                return bindings.get(symbol_id).copied().unwrap_or(ty);
            }
            TypeKind::Class { type_args, .. }
            | TypeKind::Interface { type_args, .. }
            | TypeKind::Enum { type_args, .. }
            | TypeKind::Abstract { type_args, .. }
            | TypeKind::TypeAlias { type_args, .. }
            | TypeKind::GenericInstance { type_args, .. } => {
                type_args.iter_mut().for_each(|arg| *arg = sub(*arg));
            }
            TypeKind::Array { element_type } => *element_type = sub(*element_type),
            TypeKind::Optional { inner_type } => *inner_type = sub(*inner_type),
            TypeKind::Function {
                params,
                return_type,
                ..
            } => {
                params.iter_mut().for_each(|param| *param = sub(*param));
                *return_type = sub(*return_type);
            }
            TypeKind::Anonymous { fields } => {
                fields
                    .iter_mut()
                    .for_each(|field| field.type_id = sub(field.type_id));
            }
            _ => return ty,
        }
        if kind == original {
            ty
        } else {
            self.type_table.borrow_mut().create_type(kind)
        }
    }

    fn inline_expression_deep(
        &mut self,
        expr: &TypedExpression,
        this_replacement: &HirExpr,
        param_map: &BTreeMap<SymbolId, HirExpr>,
        expected_type: TypeId,
    ) -> HirExpr {
        let expression_type = self.abstract_inline_type(expr.expr_type, this_replacement.ty);
        let kind_name = match &expr.kind {
            TypedExpressionKind::Literal { .. } => "Literal",
            TypedExpressionKind::Variable { .. } => "Variable",
            TypedExpressionKind::FieldAccess { .. } => "FieldAccess",
            TypedExpressionKind::MethodCall { .. } => "MethodCall",
            TypedExpressionKind::BinaryOp { .. } => "BinaryOp",
            TypedExpressionKind::UnaryOp { .. } => "UnaryOp",
            TypedExpressionKind::This { .. } => "This",
            TypedExpressionKind::New { .. } => "New",
            _ => "Other",
        };
        // println!("DEBUG inline_expression_deep: Processing {}", kind_name);
        match &expr.kind {
            // `this` is the receiver read as the underlying type, which is how
            // the body typed it: `asString().indexOf(..)` is a String call.
            // A type parameter (`abstract W<T>(T)`) keeps the receiver's type.
            TypedExpressionKind::This { .. } => {
                let mut receiver = this_replacement.clone();
                if !self.is_type_parameter(expression_type) {
                    receiver.ty = expression_type;
                }
                receiver
            }

            // If it's a variable reference, check if it's a parameter
            TypedExpressionKind::Variable { symbol_id, .. } => {
                if let Some(replacement) = param_map.get(symbol_id) {
                    replacement.clone()
                } else if self
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .is_some_and(|s| self.string_interner.get(s.name) == Some("this"))
                {
                    // An implicit receiver the typer spelled as the `this`
                    // variable (a bare `get(0)` inside the abstract).
                    let mut receiver = this_replacement.clone();
                    if !self.is_type_parameter(expression_type) {
                        receiver.ty = expression_type;
                    }
                    receiver
                } else {
                    // Not a parameter, lower normally
                    self.lower_expression(expr)
                }
            }

            // For method calls on parameters, optimize identity methods like toInt()
            TypedExpressionKind::MethodCall {
                receiver: inner_receiver,
                method_symbol,
                type_arguments,
                arguments,
                ..
            } => {
                // println!("DEBUG inline_expression_deep: Found MethodCall on {:?}", method_symbol);

                // Special optimization: if receiver is a parameter and method is an identity method (toInt, etc.)
                // just return the substituted parameter value directly
                if let TypedExpressionKind::Variable { symbol_id } = &inner_receiver.kind {
                    if let Some(replacement) = param_map.get(symbol_id) {
                        // println!("DEBUG inline_expression_deep: Receiver is parameter {:?}", symbol_id);

                        // Check if this is an identity method
                        // First get the symbol, then get its name
                        if let Some(symbol) = self.symbol_table.get_symbol(*method_symbol) {
                            if let Some(method_name_str) = self.string_interner.get(symbol.name) {
                                // println!("DEBUG inline_expression_deep: Method name is {}", method_name_str);
                                if method_name_str == "toInt"
                                    || (method_name_str == "toFloat" && {
                                        let table = self.type_table.borrow();
                                        let mut ty = replacement.ty;
                                        for _ in 0..16 {
                                            match table.get(ty).map(|t| &t.kind) {
                                                Some(TypeKind::TypeAlias {
                                                    target_type, ..
                                                }) => ty = *target_type,
                                                Some(TypeKind::Abstract {
                                                    underlying: Some(inner),
                                                    ..
                                                }) => ty = *inner,
                                                _ => break,
                                            }
                                        }
                                        matches!(
                                            table.get(ty).map(|t| &t.kind),
                                            Some(TypeKind::Float)
                                        )
                                    })
                                    || method_name_str == "toString"
                                {
                                    // println!("DEBUG inline_expression_deep: Optimizing identity method - returning receiver");
                                    return replacement.clone();
                                }
                            }
                        }
                    }
                }

                // Otherwise, substitute receiver and arguments and create call
                // println!("DEBUG inline_expression_deep: Creating Call expression for method");
                let mut lowered_receiver = self.inline_expression_deep(
                    inner_receiver,
                    this_replacement,
                    param_map,
                    inner_receiver.expr_type,
                );
                // `this.m()` in an abstract calls `m` on the underlying value.
                if matches!(inner_receiver.kind, TypedExpressionKind::This { .. })
                    && inner_receiver.expr_type.is_valid()
                {
                    lowered_receiver.ty =
                        self.abstract_inline_type(inner_receiver.expr_type, this_replacement.ty);
                }
                let lowered_args: Vec<HirExpr> = arguments
                    .iter()
                    .map(|arg| {
                        self.inline_expression_deep(arg, this_replacement, param_map, arg.expr_type)
                    })
                    .collect();

                let mut call_args = vec![lowered_receiver];
                call_args.extend(lowered_args);

                HirExpr::new(
                    HirExprKind::Call {
                        target: CallTarget::Method {
                            method: *method_symbol,
                        },
                        callee: Box::new(HirExpr::new(
                            HirExprKind::Variable {
                                symbol: *method_symbol,
                                capture_mode: None,
                            },
                            expression_type,
                            self.current_lifetime,
                            expr.source_location,
                        )),
                        type_args: type_arguments.clone(),
                        args: call_args,
                        is_method: true,
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // For binary operations, recursively inline both operands
            TypedExpressionKind::BinaryOp {
                operator,
                left,
                right,
            } => {
                let lowered_left =
                    self.inline_expression_deep(left, this_replacement, param_map, left.expr_type);
                let lowered_right = self.inline_expression_deep(
                    right,
                    this_replacement,
                    param_map,
                    right.expr_type,
                );

                let base_op = Self::compound_assignment_operator(operator);
                if *operator == BinaryOperator::Assign || base_op.is_some() {
                    let mut statements = Vec::new();
                    let target =
                        self.bind_hir_assignment_target(lowered_left.clone(), &mut statements);
                    let lhs = match &target.kind {
                        HirExprKind::Variable { symbol, .. } => Some(HirLValue::Variable(*symbol)),
                        HirExprKind::Field { object, field } => Some(HirLValue::Field {
                            object: object.clone(),
                            field: *field,
                        }),
                        HirExprKind::Index { object, index } => Some(HirLValue::Index {
                            object: object.clone(),
                            index: index.clone(),
                        }),
                        _ => None,
                    };
                    if let Some(lhs) = lhs {
                        let rhs = if let Some(base_op) = base_op {
                            HirExpr::new(
                                HirExprKind::Binary {
                                    op: self.convert_binary_op(&base_op),
                                    lhs: Box::new(target),
                                    rhs: Box::new(lowered_right),
                                },
                                expression_type,
                                self.current_lifetime,
                                expr.source_location,
                            )
                        } else {
                            lowered_right
                        };
                        statements.push(HirStatement::Assign { lhs, rhs, op: None });
                        return HirExpr::new(
                            HirExprKind::Block(HirBlock::new(statements, self.current_scope)),
                            expression_type,
                            self.current_lifetime,
                            expr.source_location,
                        );
                    }
                }
                HirExpr::new(
                    HirExprKind::Binary {
                        op: self.convert_binary_op(operator),
                        lhs: Box::new(lowered_left),
                        rhs: Box::new(lowered_right),
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // For unary operations, recursively inline the operand
            TypedExpressionKind::UnaryOp { operator, operand } => {
                let lowered_operand = self.inline_expression_deep(
                    operand,
                    this_replacement,
                    param_map,
                    operand.expr_type,
                );

                HirExpr::new(
                    HirExprKind::Unary {
                        op: self.convert_unary_op(operator),
                        operand: Box::new(lowered_operand),
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            TypedExpressionKind::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                let condition = self.inline_expression_deep(
                    condition,
                    this_replacement,
                    param_map,
                    condition.expr_type,
                );
                let then_expr = self.inline_expression_deep(
                    then_expr,
                    this_replacement,
                    param_map,
                    then_expr.expr_type,
                );
                let else_expr = else_expr
                    .as_ref()
                    .map(|value| {
                        self.inline_expression_deep(
                            value,
                            this_replacement,
                            param_map,
                            value.expr_type,
                        )
                    })
                    .unwrap_or_else(|| self.make_null_literal());
                HirExpr::new(
                    HirExprKind::If {
                        condition: Box::new(condition),
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // Aggregate initializers can reference the constructor's parameters
            // just like arithmetic. Ordinary lowering here loses those bindings.
            TypedExpressionKind::ObjectLiteral { fields, .. } => HirExpr::new(
                HirExprKind::ObjectLiteral {
                    fields: fields
                        .iter()
                        .map(|field| {
                            (
                                field.name.clone(),
                                self.inline_expression_deep(
                                    &field.value,
                                    this_replacement,
                                    param_map,
                                    field.value.expr_type,
                                ),
                            )
                        })
                        .collect(),
                },
                expression_type,
                self.current_lifetime,
                expr.source_location,
            ),
            TypedExpressionKind::ArrayLiteral { elements } => HirExpr::new(
                HirExprKind::Array {
                    elements: elements
                        .iter()
                        .map(|element| {
                            self.inline_expression_deep(
                                element,
                                this_replacement,
                                param_map,
                                element.expr_type,
                            )
                        })
                        .collect(),
                },
                expression_type,
                self.current_lifetime,
                expr.source_location,
            ),

            // For New expressions, recursively inline constructor arguments
            TypedExpressionKind::New {
                class_type,
                type_arguments,
                arguments,
                class_name: tast_class_name,
            } => {
                let lowered_args: Vec<HirExpr> = arguments
                    .iter()
                    .map(|arg| {
                        self.inline_expression_deep(arg, this_replacement, param_map, expected_type)
                    })
                    .collect();

                // Fix the type information: if class_type is UNKNOWN/invalid, use expected_type
                let fixed_class_type = if *class_type == TypeId::invalid() {
                    // debug!(": Fixing New expression type from UNKNOWN to {:?}", expected_type);
                    expected_type
                } else {
                    self.abstract_inline_type(*class_type, this_replacement.ty)
                };
                let type_args: Vec<TypeId> = type_arguments
                    .iter()
                    .map(|&ty| self.abstract_inline_type(ty, this_replacement.ty))
                    .collect();

                if let Some(value) = self.expand_abstract_constructor_with_args(
                    fixed_class_type,
                    &lowered_args,
                    expected_type,
                ) {
                    return value;
                }
                // An imported abstract's constructor runs, as on the non-inlined path.
                let ctor_args = lowered_args.clone();
                if let Some(call) = self.call_abstract_constructor_with(
                    fixed_class_type,
                    ctor_args.len(),
                    fixed_class_type,
                    expr.source_location,
                    move |_| ctor_args,
                ) {
                    return call;
                }

                // Use class_name from TAST if available, otherwise extract from TypeId
                let class_name = tast_class_name.or_else(|| {
                    self.type_table
                        .borrow()
                        .get(fixed_class_type)
                        .and_then(|type_ref| {
                            if let crate::tast::TypeKind::Class { symbol_id, .. } = &type_ref.kind {
                                self.symbol_table
                                    .get_symbol(*symbol_id)
                                    .and_then(|sym| Some(sym.name))
                            } else {
                                None
                            }
                        })
                });

                HirExpr::new(
                    HirExprKind::New {
                        class_type: fixed_class_type,
                        type_args,
                        args: lowered_args,
                        class_name,
                    },
                    self.abstract_inline_type(expected_type, this_replacement.ty),
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // For casts, recursively inline to substitute `this` and parameters.
            // All cast kinds need inlining so that `cast this : Int` (Explicit),
            // `(this : Int)` (Checked), and `cast value` (Unsafe/Implicit) all
            // correctly substitute the receiver and parameters.
            TypedExpressionKind::Cast {
                expression,
                target_type,
                cast_kind,
            } => {
                let lowered_inner = self.inline_expression_deep(
                    expression,
                    this_replacement,
                    param_map,
                    expression.expr_type,
                );

                // `abstract` is the receiver, which already has its abstract
                // type with the caller's type arguments.
                let abstract_of =
                    |ty: TypeId| match self.type_table.borrow().get(ty).map(|t| &t.kind) {
                        Some(TypeKind::Abstract { symbol_id, .. }) => Some(*symbol_id),
                        _ => None,
                    };
                if matches!(expression.kind, TypedExpressionKind::This { .. })
                    && abstract_of(lowered_inner.ty)
                        .is_some_and(|owner| abstract_of(*target_type) == Some(owner))
                {
                    return lowered_inner;
                }

                // For abstract method inlining, `cast this` (Unsafe → Dynamic) is a no-op
                // because `this` is already the underlying type. Eliminate the spurious cast
                // to avoid Int→Ptr(Dynamic)→Int roundtrip that causes SIGSEGV at runtime.
                // Resolve both types through abstract→underlying to compare.
                let resolve_to_underlying = |ty: TypeId| -> TypeId {
                    let tt = self.type_table.borrow();
                    match tt.get(ty).map(|t| &t.kind) {
                        Some(crate::tast::TypeKind::Abstract {
                            underlying: Some(u),
                            ..
                        }) => *u,
                        _ => ty,
                    }
                };
                let from_resolved = resolve_to_underlying(lowered_inner.ty);
                let to_resolved = resolve_to_underlying(*target_type);
                if from_resolved == to_resolved {
                    return lowered_inner;
                }
                // Also skip Unsafe cast to Dynamic when inner is already a concrete type
                // (e.g., `cast this` in abstract method where this is the underlying type)
                // Also covers abstract types whose underlying type is concrete (e.g., Color→Int)
                if matches!(cast_kind, CastKind::Unsafe) {
                    let tt = self.type_table.borrow();
                    let target_is_dynamic = tt
                        .get(*target_type)
                        .map(|t| matches!(t.kind, crate::tast::TypeKind::Dynamic))
                        .unwrap_or(false);
                    let is_concrete = |ty: TypeId| -> bool {
                        match tt.get(ty).map(|t| &t.kind) {
                            Some(crate::tast::TypeKind::Int)
                            | Some(crate::tast::TypeKind::Float)
                            | Some(crate::tast::TypeKind::Bool)
                            | Some(crate::tast::TypeKind::String) => true,
                            Some(crate::tast::TypeKind::Abstract {
                                underlying: Some(u),
                                ..
                            }) => {
                                matches!(
                                    tt.get(*u).map(|t| &t.kind),
                                    Some(crate::tast::TypeKind::Int)
                                        | Some(crate::tast::TypeKind::Float)
                                        | Some(crate::tast::TypeKind::Bool)
                                        | Some(crate::tast::TypeKind::String)
                                )
                            }
                            _ => false,
                        }
                    };
                    let inner_is_concrete = is_concrete(lowered_inner.ty);
                    drop(tt);
                    if target_is_dynamic && inner_is_concrete {
                        return lowered_inner;
                    }
                }

                let is_safe = matches!(
                    cast_kind,
                    CastKind::Checked | CastKind::Implicit | CastKind::Explicit
                );
                HirExpr::new(
                    HirExprKind::Cast {
                        expr: Box::new(lowered_inner),
                        target: *target_type,
                        is_safe,
                        is_checked: matches!(cast_kind, CastKind::Explicit),
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // A static call inside an inlined abstract method can reference
            // one of that method's parameters, for example:
            //
            //     static function make(f:Float) return Std.int(f);
            //
            // Falling through to `lower_expression` here lowers the original
            // `f` in the caller's scope, where the abstract method parameter
            // does not exist. The missing value then becomes the type default
            // (`0.0` in this example). Recursively lower the arguments through
            // this inliner so parameter substitutions survive nested calls.
            TypedExpressionKind::StaticMethodCall {
                class_symbol,
                method_symbol,
                type_arguments,
                arguments,
            } => {
                let lowered_args: Vec<HirExpr> = arguments
                    .iter()
                    .map(|arg| {
                        self.inline_expression_deep(arg, this_replacement, param_map, arg.expr_type)
                    })
                    .collect();

                let class_name = self
                    .symbol_table
                    .get_symbol(*class_symbol)
                    .and_then(|s| self.string_interner.get(s.name));
                let method_name = self
                    .symbol_table
                    .get_symbol(*method_symbol)
                    .and_then(|s| self.string_interner.get(s.name));
                if matches!(class_name, Some("Std"))
                    && matches!(method_name, Some("is") | Some("isOfType"))
                    && arguments.len() == 2
                {
                    let kind = if let Some(expected) = self
                        .named_type_value(&lowered_args[1])
                        .filter(|_| !self.is_type_value_expr(&lowered_args[0]))
                    {
                        HirExprKind::TypeCheck {
                            expr: Box::new(lowered_args[0].clone()),
                            expected,
                        }
                    } else {
                        HirExprKind::RuntimeTypeCheck {
                            expr: Box::new(lowered_args[0].clone()),
                            expected_expr: Box::new(lowered_args[1].clone()),
                        }
                    };
                    return HirExpr::new(
                        kind,
                        expression_type,
                        self.current_lifetime,
                        expr.source_location,
                    );
                }

                let class_type = self
                    .symbol_table
                    .get_symbol(*class_symbol)
                    .map(|s| s.type_id)
                    .unwrap_or_else(|| self.get_dynamic_type());
                let method_type = self
                    .symbol_table
                    .get_symbol(*method_symbol)
                    .map(|s| s.type_id)
                    .unwrap_or(expression_type);

                HirExpr::new(
                    HirExprKind::Call {
                        target: CallTarget::Static {
                            class: *class_symbol,
                            method: *method_symbol,
                        },
                        callee: Box::new(HirExpr::new(
                            HirExprKind::Field {
                                object: Box::new(HirExpr::new(
                                    HirExprKind::Variable {
                                        symbol: *class_symbol,
                                        capture_mode: None,
                                    },
                                    class_type,
                                    self.current_lifetime,
                                    expr.source_location,
                                )),
                                field: *method_symbol,
                            },
                            method_type,
                            self.current_lifetime,
                            expr.source_location,
                        )),
                        type_args: type_arguments.clone(),
                        args: lowered_args,
                        is_method: false,
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // For field access on parameters (e.g., `rhs.toInt()`),
            // recursively inline the object expression
            TypedExpressionKind::FieldAccess {
                object,
                field_symbol,
                ..
            } if matches!(&object.kind, TypedExpressionKind::Variable { symbol_id } if param_map.contains_key(symbol_id))
                || matches!(&object.kind, TypedExpressionKind::This { .. }) =>
            {
                let mut lowered_object = self.inline_expression_deep(
                    object,
                    this_replacement,
                    param_map,
                    object.expr_type,
                );
                // An abstract's `this` accesses fields on its underlying type.
                if matches!(object.kind, TypedExpressionKind::This { .. })
                    && object.expr_type.is_valid()
                {
                    lowered_object.ty = object.expr_type;
                }
                HirExpr::new(
                    HirExprKind::Field {
                        object: Box::new(lowered_object),
                        field: *field_symbol,
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // For switch expressions, inline the discriminant and case bodies
            // to substitute `this` and parameters (e.g., `toName()` with switch body)
            TypedExpressionKind::Switch {
                discriminant,
                cases,
                default_case,
            } => {
                // Inline the discriminant (may contain `this` or param references)
                let inlined_discriminant = self.inline_expression_deep(
                    discriminant,
                    this_replacement,
                    param_map,
                    discriminant.expr_type,
                );

                // Build if-then-else chain (same strategy as value matching in lower_expression)
                let mut current_expr = default_case
                    .as_ref()
                    .map(|d| {
                        self.inline_expression_deep(d, this_replacement, param_map, d.expr_type)
                    })
                    .unwrap_or_else(|| self.make_null_literal());

                let bool_type = self.get_bool_type();

                for case in cases.iter().rev() {
                    // Inline case body
                    let case_body = match &case.body {
                        TypedStatement::Expression { expression, .. } => self
                            .inline_expression_deep(
                                expression,
                                this_replacement,
                                param_map,
                                expression.expr_type,
                            ),
                        _ => {
                            // For non-expression bodies, lower normally (no this/param refs expected)
                            let block = HirBlock {
                                statements: vec![self.lower_statement(&case.body)],
                                expr: None,
                                scope: self.current_scope,
                            };
                            HirExpr::new(
                                HirExprKind::Block(block),
                                expression_type,
                                self.current_lifetime,
                                expr.source_location,
                            )
                        }
                    };

                    // Lower case value (typically a literal — no this/param substitution needed)
                    let case_value = self.lower_expression(&case.case_value);

                    // Build condition: discriminant == case_value
                    let mut condition = HirExpr::new(
                        HirExprKind::Binary {
                            op: HirBinaryOp::Eq,
                            lhs: Box::new(inlined_discriminant.clone()),
                            rhs: Box::new(case_value),
                        },
                        bool_type,
                        self.current_lifetime,
                        expr.source_location,
                    );

                    // Add guard if present
                    if let Some(guard) = &case.guard {
                        let guard_expr = self.inline_expression_deep(
                            guard,
                            this_replacement,
                            param_map,
                            guard.expr_type,
                        );
                        condition = HirExpr::new(
                            HirExprKind::Binary {
                                op: HirBinaryOp::And,
                                lhs: Box::new(condition),
                                rhs: Box::new(guard_expr),
                            },
                            bool_type,
                            self.current_lifetime,
                            expr.source_location,
                        );
                    }

                    current_expr = HirExpr::new(
                        HirExprKind::If {
                            condition: Box::new(condition),
                            then_expr: Box::new(case_body),
                            else_expr: Box::new(current_expr),
                        },
                        expression_type,
                        self.current_lifetime,
                        expr.source_location,
                    );
                }

                current_expr
            }

            // `this[i]` in an `@:arrayAccess` body: both sides carry
            // substitutions.
            TypedExpressionKind::ArrayAccess { array, index } => {
                let object = self.inline_expression_deep(
                    array,
                    this_replacement,
                    param_map,
                    array.expr_type,
                );
                let index = self.inline_expression_deep(
                    index,
                    this_replacement,
                    param_map,
                    index.expr_type,
                );
                HirExpr::new(
                    HirExprKind::Index {
                        object: Box::new(object),
                        index: Box::new(index),
                    },
                    expression_type,
                    self.current_lifetime,
                    expr.source_location,
                )
            }

            // `'$this.$name'`: the parts carry substitutions.
            TypedExpressionKind::StringInterpolation { parts } => {
                let string_type = self.get_string_type();
                let location = expr.source_location;
                let empty = self.intern_str("");
                let mut result = HirExpr::new(
                    HirExprKind::Literal(HirLiteral::String(empty)),
                    string_type,
                    self.current_lifetime,
                    location,
                );
                for part in parts {
                    let part_expr = match part {
                        StringInterpolationPart::String(text) => HirExpr::new(
                            HirExprKind::Literal(HirLiteral::String(self.intern_str(text))),
                            string_type,
                            self.current_lifetime,
                            location,
                        ),
                        StringInterpolationPart::Expression(e) => {
                            self.inline_expression_deep(e, this_replacement, param_map, e.expr_type)
                        }
                    };
                    result = HirExpr::new(
                        HirExprKind::Binary {
                            op: HirBinaryOp::Add,
                            lhs: Box::new(result),
                            rhs: Box::new(part_expr),
                        },
                        string_type,
                        self.current_lifetime,
                        location,
                    );
                }
                result
            }

            // For other expressions, lower them normally
            _ => self.lower_expression(expr),
        }
    }

    /// Lower an expression to a literal pattern
    fn lower_expression_as_literal(&mut self, expr: &TypedExpression) -> HirLiteral {
        match &expr.kind {
            TypedExpressionKind::Literal { value } => self.lower_literal(value),
            _ => HirLiteral::Bool(false), // Default
        }
    }

    /// Whether an ancestor of `class_type` declares a constructor this call's
    /// argument count fits. A class that declares none inherits its parent's.
    fn inherits_constructor_for(&self, class_type: TypeId, arg_count: usize) -> bool {
        let Some(file) = &self.current_file else {
            return false;
        };
        let mut current = self.type_table.borrow().get_type_symbol(class_type);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..16 {
            let Some(sym) = current else { return false };
            if !seen.insert(sym) {
                return false;
            }
            let Some(class) = file.classes.iter().find(|c| c.symbol_id == sym) else {
                // The parent is not in this file. Its constructor, if any, is
                // bound by name later; refusing the call here would reject code
                // that does compile.
                return true;
            };
            if let Some(ctor) = class.constructors.first() {
                // An optional parameter may be omitted, so the call fits when it
                // passes no more arguments than the constructor declares.
                return arg_count <= ctor.parameters.len();
            }
            current = class
                .super_class
                .and_then(|t| self.type_table.borrow().get_type_symbol(t));
        }
        false
    }

    /// Validate that a constructor exists for the given class type and argument count
    fn validate_constructor(
        &mut self,
        class_type: TypeId,
        arg_count: usize,
        location: SourceLocation,
    ) {
        // Check if we have a current file being processed
        if let Some(file) = &self.current_file {
            // Look up the class type in the original TAST data
            for class in &file.classes {
                // Get the type symbol for this class
                if let Some(class_symbol_id) = self.type_table.borrow().get_type_symbol(class_type)
                {
                    // Check if this matches our class symbol
                    if class.symbol_id == class_symbol_id {
                        // Check if the class has a constructor
                        let has_constructor = !class.constructors.is_empty();

                        if !has_constructor {
                            // In Haxe, classes without explicit constructors have
                            // an implicit default (no-arg) constructor -- unless
                            // they extend one that declares a constructor, which
                            // they inherit, arity and all. `class Child extends
                            // Parent {}` with `new Parent(x)` is `new Child(12)`.
                            if arg_count > 0 && self.inherits_constructor_for(class_type, arg_count)
                            {
                                return;
                            }
                            if arg_count > 0 {
                                let class_name_str = self
                                    .string_interner
                                    .get(class.name)
                                    .unwrap_or("?")
                                    .to_string();
                                let error_msg = format!(
                                    "Class '{}' has no constructor but 'new' was called with {} arguments",
                                    class_name_str, arg_count
                                );
                                self.add_error(&error_msg, location);
                            }
                            return;
                        }

                        // Basic validation passed
                        // Note: Enhanced validation features are tracked in BACKLOG.md
                        return;
                    }
                }
            }
        }

        // Class not found in current file - might be from imported module
        // Enhanced cross-module lookup tracked in BACKLOG.md
    }

    /// Compute captured variables for a lambda/closure
    ///
    /// Returns a list of variables that are:
    /// 1. Referenced in the lambda body
    /// 2. NOT lambda parameters
    /// 3. NOT defined locally within the lambda
    ///
    /// These are free variables that need to be captured from the enclosing scope.
    fn compute_captures(
        &self,
        body: &[TypedStatement],
        param_symbols: &std::collections::BTreeSet<SymbolId>,
    ) -> Vec<HirCapture> {
        use std::collections::{BTreeMap, BTreeSet};

        // Collect all variable references with their types
        let mut referenced_vars: BTreeMap<SymbolId, TypeId> = BTreeMap::new();
        for stmt in body {
            self.collect_var_refs_stmt(stmt, &mut referenced_vars);
        }

        // Remove parameters and local definitions
        let mut locally_defined = param_symbols.clone();
        for stmt in body {
            self.collect_local_defs_stmt(stmt, &mut locally_defined);
        }

        // A parameter's symbol records the lexical scope owned by this
        // closure. Syntax-specific definition collectors are useful for
        // parameterless closures, but they cannot be the authority: switch
        // binders, catches and comprehensions have accumulated several TAST
        // representations over time. Any non-`this` binding declared in this
        // scope or one created beneath it is local by construction.
        let closure_scope = param_symbols
            .iter()
            .find_map(|symbol| self.symbol_table.get_symbol(*symbol).map(|s| s.scope_id));

        // Free variables are those referenced but not locally defined
        let captures: Vec<_> = referenced_vars
            .into_iter()
            .filter(|(sym, _)| {
                if locally_defined.contains(sym) {
                    return false;
                }
                if *sym == SymbolId::from_raw(0) {
                    return true;
                }

                // Only lexical bindings live in a closure environment. Enum
                // constructors, fields and named functions can all appear as
                // `Variable` expressions in TAST, but MIR resolves those from
                // their declaration maps rather than the enclosing SSA scope.
                // Treating one as a capture makes closure construction look for
                // a register that cannot exist (for example `() -> Some(1)`).
                self.symbol_table.get_symbol(*sym).map_or(true, |symbol| {
                    let is_this = self
                        .string_interner
                        .get(symbol.name)
                        .map(|name| name == "this")
                        .unwrap_or(false);
                    let declared_inside = closure_scope
                        .map(|scope| symbol.scope_id >= scope && !is_this)
                        .unwrap_or(false);
                    !declared_inside
                        && !symbol.is_static()
                        && matches!(
                            symbol.kind,
                            crate::tast::SymbolKind::Variable | crate::tast::SymbolKind::Parameter
                        )
                })
            })
            .map(|(symbol, ty)| {
                // Haxe captures mutable local bindings by reference. Capturing
                // the current SSA value loses assignments made on either side
                // of the closure boundary (`var x; () -> x = ...`). Immutable
                // bindings, fields and type/function symbols can keep their
                // value representation; object mutation still aliases through
                // the captured object pointer. `this` is never rebound.
                let mode = self
                    .symbol_table
                    .get_symbol(symbol)
                    .filter(|_| symbol != SymbolId::from_raw(0))
                    .map(|sym| {
                        let is_this = self.string_interner.get(sym.name) == Some("this");
                        if matches!(
                            sym.kind,
                            crate::tast::SymbolKind::Variable | crate::tast::SymbolKind::Parameter
                        ) && sym.mutability != crate::tast::Mutability::Immutable
                            && !is_this
                        {
                            HirCaptureMode::ByMutableRef
                        } else {
                            HirCaptureMode::ByValue
                        }
                    })
                    .unwrap_or(HirCaptureMode::ByValue);
                HirCapture { symbol, mode, ty }
            })
            .collect();

        captures
    }

    /// Collect all variable references in a statement
    fn collect_var_refs_stmt(
        &self,
        stmt: &TypedStatement,
        refs: &mut std::collections::BTreeMap<SymbolId, TypeId>,
    ) {
        match stmt {
            TypedStatement::Expression { expression, .. } => {
                self.collect_var_refs_expr(expression, refs);
            }
            TypedStatement::VarDeclaration { initializer, .. } => {
                if let Some(init) = initializer {
                    self.collect_var_refs_expr(init, refs);
                }
            }
            TypedStatement::Return { value, .. } => {
                if let Some(val) = value {
                    self.collect_var_refs_expr(val, refs);
                }
            }
            TypedStatement::If {
                condition,
                then_branch,
                else_branch,
                ..
            } => {
                self.collect_var_refs_expr(condition, refs);
                self.collect_var_refs_stmt(then_branch, refs);
                if let Some(else_stmt) = else_branch {
                    self.collect_var_refs_stmt(else_stmt, refs);
                }
            }
            TypedStatement::While {
                condition, body, ..
            } => {
                self.collect_var_refs_expr(condition, refs);
                self.collect_var_refs_stmt(body, refs);
            }
            // NOTE: every statement that can contain sub-statements/expressions MUST
            // recurse here, or a free variable referenced ONLY inside it is missed and
            // the closure ends up with an empty/incomplete capture list — at runtime the
            // body then reads a garbage value for the un-captured variable and segfaults.
            // (The classic miss was a variable used only inside a `for` body, e.g.
            // `() -> { for (i in 0...n) acc += c.method(); }` dropping `c`.)
            TypedStatement::Assignment { target, value, .. } => {
                self.collect_var_refs_expr(target, refs);
                self.collect_var_refs_expr(value, refs);
            }
            TypedStatement::Throw { exception, .. } => {
                self.collect_var_refs_expr(exception, refs);
            }
            TypedStatement::For {
                init,
                condition,
                update,
                body,
                ..
            } => {
                if let Some(init_stmt) = init {
                    self.collect_var_refs_stmt(init_stmt, refs);
                }
                if let Some(cond) = condition {
                    self.collect_var_refs_expr(cond, refs);
                }
                if let Some(upd) = update {
                    self.collect_var_refs_expr(upd, refs);
                }
                self.collect_var_refs_stmt(body, refs);
            }
            TypedStatement::ForIn { iterable, body, .. } => {
                self.collect_var_refs_expr(iterable, refs);
                self.collect_var_refs_stmt(body, refs);
            }
            TypedStatement::Try {
                body,
                catch_clauses,
                finally_block,
                ..
            } => {
                self.collect_var_refs_stmt(body, refs);
                for clause in catch_clauses {
                    if let Some(filter) = &clause.filter {
                        self.collect_var_refs_expr(filter, refs);
                    }
                    self.collect_var_refs_stmt(&clause.body, refs);
                }
                if let Some(fin) = finally_block {
                    self.collect_var_refs_stmt(fin, refs);
                }
            }
            TypedStatement::Switch {
                discriminant,
                cases,
                default_case,
                ..
            } => {
                self.collect_var_refs_expr(discriminant, refs);
                for case in cases {
                    self.collect_var_refs_expr(&case.case_value, refs);
                    for extra in &case.extra_case_values {
                        self.collect_var_refs_expr(extra, refs);
                    }
                    if let Some(guard) = &case.guard {
                        self.collect_var_refs_expr(guard, refs);
                    }
                    self.collect_var_refs_stmt(&case.body, refs);
                }
                if let Some(def) = default_case {
                    self.collect_var_refs_stmt(def, refs);
                }
            }
            TypedStatement::PatternMatch {
                value, patterns, ..
            } => {
                self.collect_var_refs_expr(value, refs);
                for arm in patterns {
                    if let Some(guard) = &arm.guard {
                        self.collect_var_refs_expr(guard, refs);
                    }
                    self.collect_var_refs_stmt(&arm.body, refs);
                }
            }
            TypedStatement::Block { statements, .. } => {
                for s in statements {
                    self.collect_var_refs_stmt(s, refs);
                }
            }
            TypedStatement::MacroExpansion {
                expanded_statements,
                ..
            } => {
                for s in expanded_statements {
                    self.collect_var_refs_stmt(s, refs);
                }
            }
            _ => {} // Break, Continue — no sub-expressions to capture
        }
    }

    /// Collect all variable references in an expression
    fn collect_var_refs_expr(
        &self,
        expr: &TypedExpression,
        refs: &mut std::collections::BTreeMap<SymbolId, TypeId>,
    ) {
        match &expr.kind {
            TypedExpressionKind::Variable { symbol_id, .. } => {
                // Store the variable with its type from the expression
                refs.insert(*symbol_id, expr.expr_type);
            }
            // The receiver, in the slot `HirExprKind::This` reads.
            TypedExpressionKind::This { this_type } => {
                refs.insert(SymbolId::from_raw(0), *this_type);
            }
            // `super.m()` dispatches on the receiver too.
            TypedExpressionKind::Super { .. } => {
                refs.entry(SymbolId::from_raw(0)).or_insert(expr.expr_type);
            }
            TypedExpressionKind::FieldAccess { object, .. } => {
                // Field access like msg.value - need to capture the object (msg)
                self.collect_var_refs_expr(object, refs);
            }
            TypedExpressionKind::ArrayAccess { array, index, .. } => {
                self.collect_var_refs_expr(array, refs);
                self.collect_var_refs_expr(index, refs);
            }
            TypedExpressionKind::MethodCall {
                receiver,
                arguments,
                ..
            } => {
                self.collect_var_refs_expr(receiver, refs);
                for arg in arguments {
                    self.collect_var_refs_expr(arg, refs);
                }
            }
            TypedExpressionKind::BinaryOp { left, right, .. } => {
                self.collect_var_refs_expr(left, refs);
                self.collect_var_refs_expr(right, refs);
            }
            TypedExpressionKind::UnaryOp { operand, .. } => {
                self.collect_var_refs_expr(operand, refs);
            }
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => {
                self.collect_var_refs_expr(function, refs);
                for arg in arguments {
                    self.collect_var_refs_expr(arg, refs);
                }
            }
            TypedExpressionKind::Return { value, .. } => {
                if let Some(val) = value {
                    self.collect_var_refs_expr(val, refs);
                }
            }
            TypedExpressionKind::Block { statements, .. } => {
                for stmt in statements {
                    self.collect_var_refs_stmt(stmt, refs);
                }
            }
            // Expression-form control flow — must recurse for the same reason as the
            // statement forms above (a free var used only here would be missed).
            TypedExpressionKind::Conditional {
                condition,
                then_expr,
                else_expr,
                ..
            } => {
                self.collect_var_refs_expr(condition, refs);
                self.collect_var_refs_expr(then_expr, refs);
                if let Some(else_e) = else_expr {
                    self.collect_var_refs_expr(else_e, refs);
                }
            }
            TypedExpressionKind::While {
                condition,
                then_expr,
                ..
            } => {
                self.collect_var_refs_expr(condition, refs);
                self.collect_var_refs_expr(then_expr, refs);
            }
            TypedExpressionKind::For { iterable, body, .. } => {
                self.collect_var_refs_expr(iterable, refs);
                self.collect_var_refs_expr(body, refs);
            }
            TypedExpressionKind::ForIn { iterable, body, .. } => {
                self.collect_var_refs_expr(iterable, refs);
                self.collect_var_refs_expr(body, refs);
            }
            TypedExpressionKind::Switch {
                discriminant,
                cases,
                default_case,
            } => {
                self.collect_var_refs_expr(discriminant, refs);
                for case in cases {
                    self.collect_var_refs_expr(&case.case_value, refs);
                    for extra in &case.extra_case_values {
                        self.collect_var_refs_expr(extra, refs);
                    }
                    if let Some(guard) = &case.guard {
                        self.collect_var_refs_expr(guard, refs);
                    }
                    self.collect_var_refs_stmt(&case.body, refs);
                }
                if let Some(default) = default_case {
                    self.collect_var_refs_expr(default, refs);
                }
            }
            // A static call (`Class.method(args)`) has no receiver but its
            // arguments still reference outer variables — dropping them here
            // loses every capture used only as a static-call argument.
            TypedExpressionKind::StaticMethodCall { arguments, .. } => {
                for arg in arguments {
                    self.collect_var_refs_expr(arg, refs);
                }
            }
            TypedExpressionKind::New { arguments, .. } => {
                for arg in arguments {
                    self.collect_var_refs_expr(arg, refs);
                }
            }
            TypedExpressionKind::Cast { expression, .. } => {
                self.collect_var_refs_expr(expression, refs);
            }
            TypedExpressionKind::Is { expression, .. } => {
                self.collect_var_refs_expr(expression, refs);
            }
            TypedExpressionKind::Await { expression, .. } => {
                self.collect_var_refs_expr(expression, refs);
            }
            TypedExpressionKind::Throw { expression, .. } => {
                self.collect_var_refs_expr(expression, refs);
            }
            TypedExpressionKind::MethodReference { receiver, .. } => {
                self.collect_var_refs_expr(receiver, refs);
            }
            TypedExpressionKind::ArrayLiteral { elements, .. } => {
                for elem in elements {
                    self.collect_var_refs_expr(elem, refs);
                }
            }
            TypedExpressionKind::MapLiteral { entries, .. } => {
                for entry in entries {
                    self.collect_var_refs_expr(&entry.key, refs);
                    self.collect_var_refs_expr(&entry.value, refs);
                }
            }
            TypedExpressionKind::ObjectLiteral { fields, .. } => {
                for field in fields {
                    self.collect_var_refs_expr(&field.value, refs);
                }
            }
            TypedExpressionKind::StringInterpolation { parts, .. } => {
                for part in parts {
                    if let StringInterpolationPart::Expression(e) = part {
                        self.collect_var_refs_expr(e, refs);
                    }
                }
            }
            TypedExpressionKind::VarDeclarationExpr { initializer, .. } => {
                self.collect_var_refs_expr(initializer, refs);
            }
            TypedExpressionKind::FinalDeclarationExpr { initializer, .. } => {
                self.collect_var_refs_expr(initializer, refs);
            }
            TypedExpressionKind::ArrayComprehension {
                for_parts,
                expression,
                ..
            } => {
                for fp in for_parts {
                    self.collect_var_refs_expr(&fp.iterator, refs);
                }
                self.collect_var_refs_expr(expression, refs);
            }
            TypedExpressionKind::MapComprehension {
                for_parts,
                key_expr,
                value_expr,
                ..
            } => {
                for fp in for_parts {
                    self.collect_var_refs_expr(&fp.iterator, refs);
                }
                self.collect_var_refs_expr(key_expr, refs);
                self.collect_var_refs_expr(value_expr, refs);
            }
            // Only a nested closure's own free variables are references from
            // the current closure. Walking its body directly leaks its params
            // and locals into the current capture list: while building
            // `(f, x) -> y -> f(x, y)`, the outer closure would then try to
            // capture `y` from its parent even though `y` belongs to the inner
            // closure. Propagate the inner capture set instead.
            TypedExpressionKind::FunctionLiteral {
                parameters, body, ..
            } => {
                let nested_params = parameters.iter().map(|p| p.symbol_id).collect();
                for capture in self.compute_captures(body, &nested_params) {
                    refs.entry(capture.symbol).or_insert(capture.ty);
                }
            }
            TypedExpressionKind::Try {
                try_expr,
                catch_clauses,
                finally_block,
                ..
            } => {
                self.collect_var_refs_expr(try_expr, refs);
                for catch in catch_clauses {
                    self.collect_var_refs_stmt(&catch.body, refs);
                }
                if let Some(finally) = finally_block {
                    self.collect_var_refs_expr(finally, refs);
                }
            }
            // Leaf / non-variable-referencing kinds.
            TypedExpressionKind::Literal { .. }
            | TypedExpressionKind::Null
            | TypedExpressionKind::Break
            | TypedExpressionKind::Continue
            | TypedExpressionKind::StaticFieldAccess { .. }
            | TypedExpressionKind::PatternPlaceholder { .. }
            | TypedExpressionKind::DollarIdent { .. }
            | TypedExpressionKind::MacroExpression { .. }
            | TypedExpressionKind::CompilerSpecific { .. } => {}
            // `@:privateAccess e` and other metadata read what `e` reads.
            TypedExpressionKind::Meta { expression, .. } => {
                self.collect_var_refs_expr(expression, refs);
            }
        }
    }

    /// Collect all locally defined variables in a statement
    fn collect_local_defs_stmt(
        &self,
        stmt: &TypedStatement,
        defs: &mut std::collections::BTreeSet<SymbolId>,
    ) {
        match stmt {
            TypedStatement::Expression { expression, .. } => {
                // FIX: Expression statements can contain Block expressions with local definitions
                self.collect_local_defs_expr(expression, defs);
            }
            TypedStatement::VarDeclaration {
                symbol_id,
                initializer,
                ..
            } => {
                defs.insert(*symbol_id);
                if let Some(initializer) = initializer {
                    self.collect_local_defs_expr(initializer, defs);
                }
            }
            TypedStatement::Return { value, .. } => {
                if let Some(value) = value {
                    self.collect_local_defs_expr(value, defs);
                }
            }
            TypedStatement::Assignment { target, value, .. } => {
                self.collect_local_defs_expr(target, defs);
                self.collect_local_defs_expr(value, defs);
            }
            TypedStatement::Throw { exception, .. } => {
                self.collect_local_defs_expr(exception, defs);
            }
            TypedStatement::Block { statements, .. } => {
                // Recursively collect from all statements in the block
                for s in statements {
                    self.collect_local_defs_stmt(s, defs);
                }
            }
            TypedStatement::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.collect_local_defs_stmt(then_branch, defs);
                if let Some(else_stmt) = else_branch {
                    self.collect_local_defs_stmt(else_stmt, defs);
                }
            }
            TypedStatement::While { body, .. } => {
                self.collect_local_defs_stmt(body, defs);
            }
            TypedStatement::For { init, body, .. } => {
                // For loops can have init declarations
                if let Some(init_stmt) = init {
                    self.collect_local_defs_stmt(init_stmt, defs);
                }
                self.collect_local_defs_stmt(body, defs);
            }
            TypedStatement::ForIn {
                value_var,
                key_var,
                body,
                ..
            } => {
                // For-in loops define iteration variables
                defs.insert(*value_var);
                if let Some(key) = key_var {
                    defs.insert(*key);
                }
                self.collect_local_defs_stmt(body, defs);
            }
            TypedStatement::Try {
                body,
                catch_clauses,
                finally_block,
                ..
            } => {
                self.collect_local_defs_stmt(body, defs);
                for clause in catch_clauses {
                    defs.insert(clause.exception_variable);
                    self.collect_local_defs_stmt(&clause.body, defs);
                }
                if let Some(finally) = finally_block {
                    self.collect_local_defs_stmt(finally, defs);
                }
            }
            TypedStatement::Switch {
                cases,
                default_case,
                ..
            } => {
                for case in cases {
                    self.collect_switch_pattern_defs(&case.case_value, defs);
                    for extra in &case.extra_case_values {
                        self.collect_switch_pattern_defs(extra, defs);
                    }
                    self.collect_local_defs_stmt(&case.body, defs);
                }
                if let Some(default) = default_case {
                    self.collect_local_defs_stmt(default, defs);
                }
            }
            TypedStatement::PatternMatch { patterns, .. } => {
                for arm in patterns {
                    defs.extend(arm.bound_variables.iter().copied());
                    self.collect_local_defs_stmt(&arm.body, defs);
                }
            }
            TypedStatement::MacroExpansion {
                expanded_statements,
                ..
            } => {
                for statement in expanded_statements {
                    self.collect_local_defs_stmt(statement, defs);
                }
            }
            _ => {} // Other statement types
        }
    }

    /// Collect all locally defined variables in an expression (e.g., Block expressions)
    fn collect_local_defs_expr(
        &self,
        expr: &TypedExpression,
        defs: &mut std::collections::BTreeSet<SymbolId>,
    ) {
        match &expr.kind {
            TypedExpressionKind::VarDeclarationExpr { symbol_id, .. }
            | TypedExpressionKind::FinalDeclarationExpr { symbol_id, .. } => {
                defs.insert(*symbol_id);
            }
            // Expression-bodied local functions represent `return switch ...`
            // as an expression node, not a TypedStatement::Return. Recurse or
            // pattern variables declared by that switch are mistaken for
            // values captured from the local function's parent.
            TypedExpressionKind::Return { value, .. } => {
                if let Some(value) = value {
                    self.collect_local_defs_expr(value, defs);
                }
            }
            TypedExpressionKind::Block { statements, .. } => {
                for stmt in statements {
                    self.collect_local_defs_stmt(stmt, defs);
                }
            }
            TypedExpressionKind::While { then_expr, .. } => {
                self.collect_local_defs_expr(then_expr, defs);
            }
            TypedExpressionKind::For { variable, body, .. } => {
                // For expressions define iteration variable
                defs.insert(*variable);
                self.collect_local_defs_expr(body, defs);
            }
            TypedExpressionKind::ForIn {
                value_var,
                key_var,
                body,
                ..
            } => {
                // For-in expressions define iteration variables
                defs.insert(*value_var);
                if let Some(key) = key_var {
                    defs.insert(*key);
                }
                self.collect_local_defs_expr(body, defs);
            }
            TypedExpressionKind::Conditional {
                then_expr,
                else_expr,
                ..
            } => {
                self.collect_local_defs_expr(then_expr, defs);
                if let Some(else_e) = else_expr {
                    self.collect_local_defs_expr(else_e, defs);
                }
            }
            TypedExpressionKind::ArrayComprehension {
                for_parts,
                expression,
                ..
            } => {
                for part in for_parts {
                    defs.insert(part.var_symbol);
                    if let Some(key) = part.key_var_symbol {
                        defs.insert(key);
                    }
                    self.collect_local_defs_expr(&part.iterator, defs);
                }
                self.collect_local_defs_expr(expression, defs);
            }
            TypedExpressionKind::MapComprehension {
                for_parts,
                key_expr,
                value_expr,
                ..
            } => {
                for part in for_parts {
                    defs.insert(part.var_symbol);
                    if let Some(key) = part.key_var_symbol {
                        defs.insert(key);
                    }
                    self.collect_local_defs_expr(&part.iterator, defs);
                }
                self.collect_local_defs_expr(key_expr, defs);
                self.collect_local_defs_expr(value_expr, defs);
            }
            TypedExpressionKind::Switch {
                cases,
                default_case,
                ..
            } => {
                for case in cases {
                    self.collect_switch_pattern_defs(&case.case_value, defs);
                    for extra in &case.extra_case_values {
                        self.collect_switch_pattern_defs(extra, defs);
                    }
                    self.collect_local_defs_stmt(&case.body, defs);
                }
                if let Some(default) = default_case {
                    self.collect_local_defs_expr(default, defs);
                }
            }
            TypedExpressionKind::Try {
                try_expr,
                catch_clauses,
                finally_block,
            } => {
                self.collect_local_defs_expr(try_expr, defs);
                for clause in catch_clauses {
                    defs.insert(clause.exception_variable);
                    self.collect_local_defs_stmt(&clause.body, defs);
                }
                if let Some(finally) = finally_block {
                    self.collect_local_defs_expr(finally, defs);
                }
            }
            // Operands and arguments can hold block expressions with their own
            // declarations.
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => {
                self.collect_local_defs_expr(function, defs);
                for arg in arguments {
                    self.collect_local_defs_expr(arg, defs);
                }
            }
            TypedExpressionKind::MethodCall {
                receiver,
                arguments,
                ..
            } => {
                self.collect_local_defs_expr(receiver, defs);
                for arg in arguments {
                    self.collect_local_defs_expr(arg, defs);
                }
            }
            TypedExpressionKind::StaticMethodCall { arguments, .. }
            | TypedExpressionKind::New { arguments, .. } => {
                for arg in arguments {
                    self.collect_local_defs_expr(arg, defs);
                }
            }
            TypedExpressionKind::BinaryOp { left, right, .. } => {
                self.collect_local_defs_expr(left, defs);
                self.collect_local_defs_expr(right, defs);
            }
            TypedExpressionKind::UnaryOp { operand, .. } => {
                self.collect_local_defs_expr(operand, defs);
            }
            TypedExpressionKind::FieldAccess { object, .. } => {
                self.collect_local_defs_expr(object, defs);
            }
            TypedExpressionKind::ArrayAccess { array, index, .. } => {
                self.collect_local_defs_expr(array, defs);
                self.collect_local_defs_expr(index, defs);
            }
            TypedExpressionKind::Cast { expression, .. } => {
                self.collect_local_defs_expr(expression, defs);
            }
            TypedExpressionKind::Meta { expression, .. } => {
                self.collect_local_defs_expr(expression, defs);
            }
            TypedExpressionKind::ArrayLiteral { elements, .. } => {
                for elem in elements {
                    self.collect_local_defs_expr(elem, defs);
                }
            }
            TypedExpressionKind::MapLiteral { entries, .. } => {
                for entry in entries {
                    self.collect_local_defs_expr(&entry.key, defs);
                    self.collect_local_defs_expr(&entry.value, defs);
                }
            }
            TypedExpressionKind::ObjectLiteral { fields, .. } => {
                for field in fields {
                    self.collect_local_defs_expr(&field.value, defs);
                }
            }
            TypedExpressionKind::StringInterpolation { parts, .. } => {
                for part in parts {
                    if let StringInterpolationPart::Expression(e) = part {
                        self.collect_local_defs_expr(e, defs);
                    }
                }
            }
            _ => {} // Other expression types don't define local variables
        }
    }

    fn collect_switch_pattern_defs(
        &self,
        pattern: &TypedExpression,
        defs: &mut std::collections::BTreeSet<SymbolId>,
    ) {
        if let TypedExpressionKind::PatternPlaceholder {
            variable_bindings, ..
        } = &pattern.kind
        {
            defs.extend(variable_bindings.iter().map(|(_, symbol)| *symbol));
        }
    }

    /// Copy parent class methods to child class's HIR method list
    /// This enables method inheritance - child instances can call parent methods
    /// Child methods should already be in the list so they override parent methods
    fn copy_parent_methods_to_hir(
        &mut self,
        child_methods: &mut Vec<HirMethod>,
        parent_type_id: TypeId,
    ) {
        // First, resolve the parent TypeId to get the parent class's SymbolId
        // parent_type_id might be an instance type, we need to find the declaration
        let parent_symbol = {
            let type_table = self.type_table.borrow();
            if let Some(type_info) = type_table.get(parent_type_id) {
                if let crate::tast::TypeKind::Class { symbol_id, .. } = &type_info.kind {
                    Some(*symbol_id)
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some(parent_sym) = parent_symbol {
            // Find the parent class in module.types by matching symbol_id
            // We need to search because the TypeId used as key might be different from parent_type_id
            for (_type_id, type_decl) in &self.module.types {
                if let HirTypeDecl::Class(parent_class) = type_decl {
                    if parent_class.symbol_id == parent_sym {
                        // Found the parent class! Clone and add its methods
                        let parent_methods = parent_class.methods.clone();

                        // Add parent methods to the child's method list
                        // They go AFTER child methods, so child methods are found first (enabling overriding)
                        for parent_method in parent_methods {
                            child_methods.push(parent_method);
                        }
                        return;
                    }
                }
            }
        }
    }
}

/// Public entry point for TAST to HIR lowering
pub fn lower_tast_to_hir(
    file: &TypedFile,
    symbol_table: &SymbolTable,
    type_table: &Rc<RefCell<TypeTable>>,
    string_interner: &mut StringInterner,
    semantic_graphs: Option<&SemanticGraphs>,
) -> Result<HirModule, Vec<LoweringError>> {
    lower_tast_to_hir_with_imports(
        file,
        symbol_table,
        type_table,
        string_interner,
        semantic_graphs,
        &[],
        &BTreeMap::new(),
    )
}

pub fn lower_tast_to_hir_with_imports(
    file: &TypedFile,
    symbol_table: &SymbolTable,
    type_table: &Rc<RefCell<TypeTable>>,
    string_interner: &mut StringInterner,
    semantic_graphs: Option<&SemanticGraphs>,
    imported_files: &[&TypedFile],
    global_inline_vars: &BTreeMap<String, crate::ir::blade::BladeInlineValue>,
) -> Result<HirModule, Vec<LoweringError>> {
    let mut context = TastToHirContext::new(
        symbol_table,
        type_table,
        string_interner,
        file.metadata
            .package_name
            .as_ref()
            .map(|n| n.to_string())
            .unwrap_or_else(|| "main".to_string()),
    );

    if let Some(graphs) = semantic_graphs {
        context.set_semantic_graphs(graphs);
    }

    // Seed inline var values from imported files so cross-file
    // static inline var references can be resolved
    if !imported_files.is_empty() {
        context.seed_inline_vars_from_imports(imported_files);
    }

    // Seed cross-file `@:op` operator method index so `a + b` works on
    // stdlib classes/abstracts (Tensor, SIMD4f, …) when the user's file
    // imports them.
    context.seed_class_operator_methods(imported_files, Some(file));
    context.imported_abstracts = imported_files
        .iter()
        .flat_map(|file| &file.abstracts)
        .map(|declaration| (declaration.symbol_id, declaration))
        .collect();

    // Seed from global inline vars (includes BLADE cache-restored constants)
    context.seed_inline_vars_from_global(global_inline_vars);

    context.lower_file(file)
}
