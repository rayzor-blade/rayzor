//! High-Level Intermediate Representation (HIR)
//!
//! HIR is the first IR level, close to Haxe source syntax but with:
//! - Fully resolved types
//! - Desugared syntax (e.g., for-in loops to iterators)
//! - Ownership and lifetime information attached
//! - Metadata preserved for optimization hints
//!
//! This matches the architecture plan where HIR preserves high-level
//! language features before lowering to MIR (SSA form).

use crate::tast::{
    InternedString, LifetimeId, ScopeId, SourceLocation, SymbolId, TypeId, Visibility,
};
use indexmap::IndexMap;
use std::collections::BTreeMap;

/// HIR Module - top-level container
#[derive(Debug, Clone)]
pub struct HirModule {
    pub name: String,
    pub imports: Vec<HirImport>,
    pub types: IndexMap<TypeId, HirTypeDecl>, // IndexMap for deterministic ordering
    pub functions: IndexMap<SymbolId, HirFunction>, // IndexMap for deterministic ordering
    pub globals: BTreeMap<SymbolId, HirGlobal>,
    pub metadata: HirMetadata,
}

/// Import declaration with resolved symbols
#[derive(Debug, Clone)]
pub struct HirImport {
    pub module_path: Vec<String>,
    pub imported_symbols: Vec<SymbolId>,
    pub alias: Option<String>,
    pub is_static_extension: bool, // for 'using' imports
}

/// Type declaration in HIR
#[derive(Debug, Clone)]
pub enum HirTypeDecl {
    Class(HirClass),
    Interface(HirInterface),
    Enum(HirEnum),
    Abstract(HirAbstract),
    TypeAlias(HirTypeAlias),
}

/// Class declaration with resolved members
#[derive(Debug, Clone)]
pub struct HirClass {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    pub visibility: Visibility,
    pub type_params: Vec<HirTypeParam>,
    pub extends: Option<TypeId>,
    /// The parent class's `SymbolId`, resolved once at TAST->HIR time.
    ///
    /// `extends` above is ambiguous by construction: it holds EITHER a TAST
    /// `TypeId` that resolves through `type_table`, OR a symbol-derived
    /// `TypeId::from_raw(parent_sym.as_raw())` used for cross-context
    /// stability. Consumers had to guess — try `type_table`, else reinterpret
    /// the raw bits as a `SymbolId` — and those two id spaces share one integer
    /// range, so a symbol-derived value could land on an unrelated real TypeId.
    /// Declaring one more type shifts TypeIds and flips such a collision on:
    /// that is how `PosException` resolved as its own parent and spun the
    /// vtable walk forever. SymbolIds are the stable cross-context identity,
    /// so record the parent symbol directly instead of recovering it by luck.
    pub extends_symbol: Option<SymbolId>,
    pub implements: Vec<TypeId>,
    pub fields: Vec<HirClassField>,
    pub methods: Vec<HirMethod>,
    pub constructor: Option<HirConstructor>,
    pub metadata: Vec<HirAttribute>,
    pub is_final: bool,
    pub is_abstract: bool,
    pub is_extern: bool,
    pub derived_traits: Vec<crate::tast::DerivedTrait>,
    pub debug_format: Option<String>,
}

/// Interface declaration
#[derive(Debug, Clone)]
pub struct HirInterface {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub extends: Vec<TypeId>,
    pub fields: Vec<HirInterfaceField>,
    pub methods: Vec<HirInterfaceMethod>,
    pub metadata: Vec<HirAttribute>,
}

/// Enum (algebraic data type) declaration
#[derive(Debug, Clone)]
pub struct HirEnum {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub variants: Vec<HirEnumVariant>,
    pub metadata: Vec<HirAttribute>,
}

/// Enum variant (constructor)
#[derive(Debug, Clone)]
pub struct HirEnumVariant {
    pub name: InternedString,
    pub native_name: Option<InternedString>,
    pub fields: Vec<HirEnumField>,
    pub discriminant: Option<i32>,
}

/// Abstract type declaration
#[derive(Debug, Clone)]
pub struct HirAbstract {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub underlying: TypeId,
    pub from_rules: Vec<HirCastRule>,
    pub to_rules: Vec<HirCastRule>,
    pub operators: Vec<HirOperatorOverload>,
    pub fields: Vec<HirClassField>,
    pub methods: Vec<HirMethod>,
    pub constructor: Option<HirConstructor>,
    pub metadata: Vec<HirAttribute>,
    /// @:forward field/method names (empty = forward all)
    pub forward_fields: Vec<InternedString>,
}

/// Cast rule for abstract types
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirCastRule {
    pub from_type: TypeId,
    pub to_type: TypeId,
    pub is_implicit: bool,
    pub cast_function: Option<SymbolId>,
}

/// Operator overload for abstract types
#[derive(Debug, Clone)]
pub struct HirOperatorOverload {
    pub operator: HirBinaryOp,
    pub implementation: SymbolId,
}

/// Type alias declaration
#[derive(Debug, Clone)]
pub struct HirTypeAlias {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub aliased_type: TypeId,
}

/// Function declaration
#[derive(Debug, Clone)]
pub struct HirFunction {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    /// Fully qualified name (e.g., "com.example.MyClass.myMethod")
    pub qualified_name: Option<InternedString>,
    pub type_params: Vec<HirTypeParam>,
    pub params: Vec<HirParam>,
    pub return_type: TypeId,
    pub body: Option<HirBlock>,
    pub metadata: Vec<HirAttribute>,
    pub is_inline: bool,
    pub is_macro: bool,
    pub is_extern: bool,
    pub calling_convention: HirCallingConvention,
    /// Flag to indicate if this is the main entry point
    pub is_main: bool,
    /// Preserve function regardless of reachability (from @:keep metadata)
    pub is_keep: bool,
    /// `@:consume` — calling this method ends the caller's binding on the
    /// receiver. Read at the call site by the move analysis.
    pub is_consume: bool,
    /// Source location of the function definition (for stack traces)
    pub source_location: crate::tast::symbols::SourceLocation,
    /// @:async function — returns lazy Future<T> instead of T
    pub is_async: bool,
}

impl HirFunction {
    /// Check if this function is an entry point (main or extern)
    pub fn is_entry_point(&self) -> bool {
        self.is_extern || self.is_main
    }
}

/// Constructor
#[derive(Debug, Clone)]
pub struct HirConstructor {
    pub params: Vec<HirParam>,
    pub super_call: Option<HirSuperCall>,
    pub field_inits: Vec<HirFieldInit>,
    /// Statements that must execute BEFORE the super() call (e.g., field assignments
    /// that the super constructor's virtual methods depend on)
    pub pre_super_stmts: Vec<HirStatement>,
    pub body: HirBlock,
}

/// HIR Statement
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HirStatement {
    /// Variable declaration with pattern
    Let {
        pattern: HirPattern,
        type_hint: Option<TypeId>,
        init: Option<HirExpr>,
        is_mutable: bool,
    },

    /// Expression statement
    Expr(HirExpr),

    /// Assignment
    Assign {
        lhs: HirLValue,
        rhs: HirExpr,
        op: Option<HirBinaryOp>, // For compound assignments
    },

    /// Return statement
    Return(Option<HirExpr>),

    /// Break statement with optional target loop symbol
    Break(Option<SymbolId>), // Optional loop symbol

    /// Continue statement with optional target loop symbol
    Continue(Option<SymbolId>), // Optional loop symbol

    /// Throw statement
    Throw(HirExpr),

    /// If statement
    If {
        condition: HirExpr,
        then_branch: HirBlock,
        else_branch: Option<HirBlock>,
    },

    /// Switch statement with pattern matching
    Switch {
        scrutinee: HirExpr,
        cases: Vec<HirMatchCase>,
    },

    /// While loop
    While {
        label: Option<SymbolId>,
        condition: HirExpr,
        body: HirBlock,
        /// Optional update block executed on continue and at end of body.
        /// Used for C-style for loops and range iteration to ensure the
        /// loop counter increment runs even on `continue`.
        continue_update: Option<HirBlock>,
    },

    /// Do-while loop
    DoWhile {
        label: Option<SymbolId>,
        body: HirBlock,
        condition: HirExpr,
    },

    /// For-in loop (desugared to iterator)
    ForIn {
        label: Option<SymbolId>,
        pattern: HirPattern,
        iterator: HirExpr,
        body: HirBlock,
    },

    /// Try-catch statement
    TryCatch {
        try_block: HirBlock,
        catches: Vec<HirCatchClause>,
        finally_block: Option<HirBlock>,
    },

    /// Labeled block
    Label { symbol: SymbolId, block: HirBlock },
}

/// HIR Expression
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirExpr {
    /// Access backing fields throughout an `@:bypassAccessor` expression.
    pub bypass_accessors: bool,
    pub kind: HirExprKind,
    pub ty: TypeId,
    pub lifetime: LifetimeId,
    pub source_location: SourceLocation,
}

/// How the type checker resolved a call.
///
/// TAST distinguishes `FunctionCall`, `MethodCall` and `StaticMethodCall` and
/// carries the resolved symbols; this preserves that through HIR instead of
/// making lowering re-derive it from the callee expression's shape.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CallTarget {
    /// Callee is an arbitrary expression that yields something callable.
    Function,
    /// `receiver.method(..)` with the method resolved.
    Method { method: SymbolId },
    /// `Class.method(..)` with both resolved.
    Static { class: SymbolId, method: SymbolId },
}

/// HIR Expression kinds
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HirExprKind {
    // === Literals ===
    Literal(HirLiteral),

    // === Variables ===
    Variable {
        symbol: SymbolId,
        capture_mode: Option<HirCaptureMode>,
    },

    // === Member access ===
    Field {
        object: Box<HirExpr>,
        field: SymbolId,
    },

    // === Array/Map access ===
    Index {
        object: Box<HirExpr>,
        index: Box<HirExpr>,
    },

    // === Function call ===
    Call {
        callee: Box<HirExpr>,
        type_args: Vec<TypeId>,
        args: Vec<HirExpr>,
        is_method: bool,
        /// Which call form the type checker resolved this to. Lowering used to
        /// recover this by matching on the shape of `callee`; carrying it here
        /// keeps the answer TAST already had.
        target: CallTarget,
    },

    // === Constructor call ===
    New {
        class_type: TypeId,
        type_args: Vec<TypeId>,
        args: Vec<HirExpr>,
        /// Optional class name for cases where TypeId is invalid (e.g., extern stdlib classes)
        /// This preserves the class name for proper constructor resolution during MIR lowering
        class_name: Option<InternedString>,
    },

    // === Operators ===
    Unary {
        op: HirUnaryOp,
        operand: Box<HirExpr>,
    },

    Binary {
        op: HirBinaryOp,
        lhs: Box<HirExpr>,
        rhs: Box<HirExpr>,
    },

    // === Type operations ===
    Cast {
        expr: Box<HirExpr>,
        target: TypeId,
        is_safe: bool,
        is_checked: bool,
    },

    TypeCheck {
        expr: Box<HirExpr>,
        expected: TypeId,
    },

    RuntimeTypeCheck {
        expr: Box<HirExpr>,
        expected_expr: Box<HirExpr>,
    },

    // === Control flow ===
    If {
        condition: Box<HirExpr>,
        then_expr: Box<HirExpr>,
        else_expr: Box<HirExpr>,
    },

    Block(HirBlock),

    // === Closures ===
    Lambda {
        params: Vec<HirParam>,
        body: Box<HirExpr>,
        captures: Vec<HirCapture>,
    },

    /// Bound method reference: `obj.method` without invocation.
    /// MIR lowering builds a closure `{ thunk_fn, receiver }` so that
    /// calling the resulting value invokes `method(receiver, ...args)`.
    /// Mirrors `TypedExpressionKind::MethodReference` from TAST.
    MethodReference {
        receiver: Box<HirExpr>,
        method_symbol: SymbolId,
    },

    // === Arrays ===
    Array {
        elements: Vec<HirExpr>,
    },

    // === Maps/Objects ===
    Map {
        entries: Vec<(HirExpr, HirExpr)>,
    },

    ObjectLiteral {
        fields: Vec<(InternedString, HirExpr)>,
    },

    // === Comprehensions ===
    ArrayComprehension {
        element: Box<HirExpr>,
        iterators: Vec<HirComprehensionIterator>,
        filter: Option<Box<HirExpr>>,
    },

    MapComprehension {
        key: Box<HirExpr>,
        value: Box<HirExpr>,
        iterators: Vec<HirComprehensionIterator>,
        filter: Option<Box<HirExpr>>,
    },

    // === String interpolation ===
    StringInterpolation {
        parts: Vec<HirStringPart>,
    },

    // === Macro expressions ===
    MacroExpansion {
        macro_name: SymbolId,
        args: Vec<HirExpr>,
    },

    Reification {
        expr: Box<HirExpr>,
    },

    // === Special forms ===
    This,
    Super,
    Null,

    // === Unsafe/Untyped ===
    Untyped(Box<HirExpr>),

    // === Inline code ===
    InlineCode {
        target: String,     // c, js, cpp, etc.
        code: Box<HirExpr>, // code expression (string literal or concat)
        args: Vec<HirExpr>, // positional arguments for {0}, {1}, etc.
    },

    // === Exception handling ===
    TryCatch {
        try_expr: Box<HirExpr>,
        catch_handlers: Vec<HirCatchHandler>,
        finally_expr: Option<Box<HirExpr>>,
    },
}

/// Catch handler for try-catch expressions
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirCatchHandler {
    pub exception_var: SymbolId,
    pub exception_type: TypeId,
    pub guard: Option<Box<HirExpr>>,
    pub body: Box<HirExpr>,
}

/// Pattern for destructuring and matching
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HirPattern {
    /// Variable binding: `x`
    Variable {
        name: InternedString,
        symbol: SymbolId,
    },

    /// Wildcard: `_`
    Wildcard,

    /// Literal pattern: `42`, `"hello"`
    Literal(HirLiteral),

    /// Constructor pattern: `Some(x)`, `Point(x, y)`
    Constructor {
        enum_type: TypeId,
        variant: InternedString,
        fields: Vec<HirPattern>,
    },

    /// Tuple pattern: `(x, y, z)`
    Tuple(Vec<HirPattern>),

    /// Array pattern: `[head, ...tail]`
    Array {
        elements: Vec<HirPattern>,
        rest: Option<Box<HirPattern>>,
    },

    /// Object pattern: `{x: px, y: py}`
    Object {
        fields: Vec<(InternedString, HirPattern)>,
        rest: bool, // allows additional fields
    },

    /// Type annotation: `(x: String)`
    Typed {
        pattern: Box<HirPattern>,
        ty: TypeId,
    },

    /// Or pattern: `1 | 2 | 3`
    Or(Vec<HirPattern>),

    /// Guard pattern: `x if x > 0`
    Guard {
        pattern: Box<HirPattern>,
        condition: HirExpr,
    },
}

/// Match case for switch statements
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirMatchCase {
    pub patterns: Vec<HirPattern>,
    pub guard: Option<HirExpr>,
    pub body: HirBlock,
}

/// Catch clause
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirCatchClause {
    pub exception_type: TypeId,
    pub exception_var: SymbolId,
    pub body: HirBlock,
}

/// L-value for assignments
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HirLValue {
    Variable(SymbolId),
    Field {
        object: Box<HirExpr>,
        field: SymbolId,
    },
    Index {
        object: Box<HirExpr>,
        index: Box<HirExpr>,
    },
}

/// Literals
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HirLiteral {
    Int(i64),
    Float(f64),
    String(InternedString),
    Bool(bool),
    Regex {
        pattern: InternedString,
        flags: InternedString,
    },
}

/// Unary operators
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HirUnaryOp {
    Not,      // !
    Neg,      // -
    BitNot,   // ~
    PreIncr,  // ++x
    PreDecr,  // --x
    PostIncr, // x++
    PostDecr, // x--
}

/// Binary operators
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HirBinaryOp {
    // Arithmetic
    Add,
    Sub,
    Mul,
    Div,
    Mod,

    // Comparison
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,

    // Logical
    And,
    Or,

    // Bitwise
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr, // Unsigned right shift (>>>)

    // Range
    Range,     // ...
    RangeExcl, // ..

    // Null coalescing
    NullCoalesce, // ??
}

/// Block of statements
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirBlock {
    pub statements: Vec<HirStatement>,
    pub expr: Option<Box<HirExpr>>, // Optional trailing expression
    pub scope: ScopeId,
}

/// Metadata/Attributes
#[derive(Debug, Clone)]
pub struct HirAttribute {
    pub name: InternedString,
    pub args: Vec<HirAttributeArg>,
}

#[derive(Debug, Clone)]
pub enum HirAttributeArg {
    Literal(HirLiteral),
    Named(InternedString, HirLiteral),
}

/// Additional HIR types for completeness

#[derive(Debug, Clone)]
pub struct HirTypeParam {
    pub name: InternedString,
    pub bounds: Vec<TypeId>,
    pub default: Option<TypeId>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirParam {
    pub symbol_id: SymbolId, // Symbol ID from TAST (needed for variable lookup in MIR)
    pub name: InternedString,
    pub ty: TypeId,
    pub default: Option<HirExpr>,
    pub is_optional: bool,
    pub is_rest: bool, // For varargs
    /// Whether a call transfers the argument's ownership here. Carried from
    /// the parameter's `@:borrow` / `@:owned`; the move analysis reads it at
    /// the call site so a signature, not argument position, decides.
    pub ownership: crate::tast::ParamOwnership,
}

#[derive(Debug, Clone)]
pub struct HirClassField {
    pub symbol_id: SymbolId, // Symbol ID from TAST (needed for field access lowering)
    pub name: InternedString,
    pub ty: TypeId,
    pub init: Option<HirExpr>,
    pub visibility: HirVisibility,
    pub is_static: bool,
    pub is_final: bool,
    pub property_access: Option<crate::tast::PropertyAccessInfo>, // Property accessor info from TAST
    pub metadata_default: Option<HirExpr>, // @:default(value) for @:derive(Default)
}

#[derive(Debug, Clone)]
pub struct HirMethod {
    pub function: HirFunction,
    pub visibility: HirVisibility,
    pub is_static: bool,
    pub is_override: bool,
    pub is_abstract: bool,
}

#[derive(Debug, Clone)]
pub struct HirInterfaceField {
    pub symbol_id: SymbolId,
    pub name: InternedString,
    pub ty: TypeId,
    pub property_access: Option<crate::tast::node::PropertyAccessInfo>,
}

#[derive(Debug, Clone)]
pub struct HirInterfaceMethod {
    pub name: InternedString,
    pub type_params: Vec<HirTypeParam>,
    pub params: Vec<HirParam>,
    pub return_type: TypeId,
}

#[derive(Debug, Clone)]
pub struct HirEnumField {
    pub name: InternedString,
    pub ty: TypeId,
}

#[derive(Debug, Clone)]
pub struct HirGlobal {
    pub symbol_id: SymbolId,
    pub ty: TypeId,
    pub init: Option<HirExpr>,
    pub is_const: bool,
}

#[derive(Debug, Clone)]
pub struct HirSuperCall {
    pub args: Vec<HirExpr>,
}

#[derive(Debug, Clone)]
pub struct HirFieldInit {
    pub field: SymbolId,
    pub value: HirExpr,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirCapture {
    pub symbol: SymbolId,
    pub mode: HirCaptureMode,
    pub ty: TypeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HirCaptureMode {
    ByValue,
    ByRef,
    ByMutableRef,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HirComprehensionIterator {
    pub pattern: HirPattern,
    pub iterator: HirExpr,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HirStringPart {
    Literal(InternedString),
    Interpolation(HirExpr),
}

#[derive(Debug, Clone, Copy)]
pub enum HirVisibility {
    Public,
    Private,
    Protected,
    Internal,
}

#[derive(Debug, Clone, Copy)]
pub enum HirCallingConvention {
    Haxe,
    C,
    Stdcall,
    Fastcall,
}

#[derive(Debug, Clone)]
pub struct HirMetadata {
    pub source_file: String,
    pub language_version: String,
    pub target_platforms: Vec<String>,
    pub optimization_hints: Vec<HirOptimizationHint>,
}

#[derive(Debug, Clone)]
pub enum HirOptimizationHint {
    Inline(SymbolId),
    NoInline(SymbolId),
    PureFunction(SymbolId),
    HotPath(Vec<SymbolId>),
    ColdPath(Vec<SymbolId>),
}

impl HirExpr {
    /// Create a new HIR expression
    pub fn new(kind: HirExprKind, ty: TypeId, lifetime: LifetimeId, loc: SourceLocation) -> Self {
        Self {
            bypass_accessors: false,
            kind,
            ty,
            lifetime,
            source_location: loc,
        }
    }
}

impl HirBlock {
    /// Create a new block
    pub fn new(statements: Vec<HirStatement>, scope: ScopeId) -> Self {
        Self {
            statements,
            expr: None,
            scope,
        }
    }

    /// Create a block with a trailing expression
    pub fn with_expr(statements: Vec<HirStatement>, expr: HirExpr, scope: ScopeId) -> Self {
        Self {
            statements,
            expr: Some(Box::new(expr)),
            scope,
        }
    }
}
