//! Call expressions, and the method resolution behind them.

use super::*;
use crate::tast::node::HasSourceLocation;
use crate::tast::{core::*, node::MemoryEffects, node::*, type_resolution, *};
use parser::{
    AbstractDecl, BinaryOp, BlockElement, ClassDecl, ClassField, ClassFieldKind, EnumConstructor,
    EnumDecl, Expr, ExprKind, Function, FunctionParam, HaxeFile, Import, InterfaceDecl, Metadata,
    Modifier, ModuleField, Package, Type, TypeDeclaration, TypeParam, TypedefDecl, UnaryOp, Using,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use tracing::warn;

/// `a` is `b` once `Null<>` is stripped from the type arguments of each.
fn same_but_nullable_args(types: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let plain = |ty: TypeId| match types.get(ty).map(|t| &t.kind) {
        Some(TypeKind::Optional { inner_type }) => *inner_type,
        _ => ty,
    };
    let args = |ty: TypeId| match types.get(ty).map(|t| &t.kind) {
        Some(TypeKind::Abstract {
            symbol_id,
            type_args,
            ..
        })
        | Some(TypeKind::Class {
            symbol_id,
            type_args,
        }) => Some((
            *symbol_id,
            type_args.iter().map(|t| plain(*t)).collect::<Vec<_>>(),
        )),
        _ => None,
    };
    a == b || matches!((args(a), args(b)), (Some(x), Some(y)) if x == y)
}

impl<'a> AstLowering<'a> {
    /// Resolve an allowed forwarded member on the instantiated storage type.
    pub(crate) fn forwarded_method_receiver(
        &mut self,
        receiver: TypeId,
        method: InternedString,
    ) -> Option<TypeId> {
        let owner = self.resolve_type_to_class_symbol(receiver)?;
        if self.context.symbol_table.get_symbol(owner)?.kind != crate::tast::SymbolKind::Abstract {
            return None;
        }
        let index = self.static_sig_index.as_ref()?.clone();
        let member = self.context.string_interner.get(method)?.to_owned();
        let mut current = receiver;
        let mut visited = std::collections::BTreeSet::new();
        while visited.insert(current) {
            let symbol = self.resolve_type_to_class_symbol(current)?;
            if self
                .resolve_declared_method_sig(symbol, method, false)
                .is_some()
                || self.lookup_data_field(symbol, method).is_some()
            {
                return (current != receiver).then_some(current);
            }
            let declaration = self.context.symbol_table.get_symbol(symbol)?;
            let name = self
                .context
                .string_interner
                .get(declaration.qualified_name.unwrap_or(declaration.name))?;
            if !index.borrow_mut().forwards_instance(name, &member) {
                return None;
            }
            let underlying = {
                let table = self.context.type_table.borrow();
                match table.get(current).map(|t| &t.kind) {
                    Some(TypeKind::Abstract {
                        underlying: Some(underlying),
                        ..
                    }) => Some(*underlying),
                    _ => None,
                }
                .or_else(|| match table.get(declaration.type_id).map(|t| &t.kind) {
                    Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                    _ => None,
                })
                .or_else(|| table.resolve_abstract_underlying(symbol))?
            };
            current = self.substitute_receiver_type(underlying, current);
        }
        None
    }

    /// Whether an expression spells `_` anywhere, which only a pattern does.
    fn expr_has_wildcard(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Ident(name) => name == "_",
            ExprKind::Call { expr: callee, args } => {
                Self::expr_has_wildcard(callee) || args.iter().any(Self::expr_has_wildcard)
            }
            ExprKind::Array(elements) => elements.iter().any(Self::expr_has_wildcard),
            _ => false,
        }
    }

    /// The pattern an expression spells, for `e.match(pattern)`.
    ///
    /// The argument was parsed in expression position, so it arrives as a call
    /// or an identifier. Mirrors the pattern parser: a bare dotted name is
    /// `Var` whatever its case (a later stage decides constructor or binding),
    /// a call is a constructor, and `_` is the wildcard.
    pub(crate) fn pattern_from_expr(expr: &Expr) -> Option<parser::haxe_ast::Pattern> {
        use parser::haxe_ast::{Pattern, TypePath};
        fn dotted_path(expr: &Expr) -> Option<Vec<String>> {
            match &expr.kind {
                ExprKind::Ident(name) => Some(vec![name.clone()]),
                ExprKind::Field { expr, field, .. } => {
                    let mut parts = dotted_path(expr)?;
                    parts.push(field.clone());
                    Some(parts)
                }
                _ => None,
            }
        }
        match &expr.kind {
            ExprKind::Ident(name) if name == "_" => Some(Pattern::Underscore),
            ExprKind::Null => Some(Pattern::Null),
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::String(_) | ExprKind::Bool(_) => {
                Some(Pattern::Const(expr.clone()))
            }
            ExprKind::Ident(_) | ExprKind::Field { .. } => {
                Some(Pattern::Var(dotted_path(expr)?.join(".")))
            }
            ExprKind::Array(elements) => Some(Pattern::Array(
                elements
                    .iter()
                    .map(Self::pattern_from_expr)
                    .collect::<Option<Vec<_>>>()?,
            )),
            ExprKind::Object(fields) => Some(Pattern::Object {
                fields: fields
                    .iter()
                    .map(|f| Some((f.name.clone(), Self::pattern_from_expr(&f.expr)?)))
                    .collect::<Option<Vec<_>>>()?,
            }),
            ExprKind::Paren(inner) => Self::pattern_from_expr(inner),
            ExprKind::Unary {
                op: parser::UnaryOp::Neg,
                ..
            } => Some(Pattern::Const(expr.clone())),
            ExprKind::Binary {
                left,
                op: parser::BinaryOp::BitOr,
                right,
            } => {
                let mut alternatives = Vec::new();
                for side in [left, right] {
                    match Self::pattern_from_expr(side)? {
                        Pattern::Or(inner) => alternatives.extend(inner),
                        other => alternatives.push(other),
                    }
                }
                Some(Pattern::Or(alternatives))
            }
            ExprKind::Call { expr: callee, args } => {
                let mut parts = dotted_path(callee)?;
                let name = parts.pop()?;
                let params = args
                    .iter()
                    .map(Self::pattern_from_expr)
                    .collect::<Option<Vec<_>>>()?;
                Some(Pattern::Constructor {
                    path: TypePath {
                        package: parts,
                        name,
                        sub: None,
                    },
                    params,
                })
            }
            _ => None,
        }
    }

    /// The class `class_symbol` extends, even when this context never lowered it.
    ///
    /// `class_parents` holds only what THIS lowering registered, so the chain
    /// ends at the first class from another module -- one hop resolves and the
    /// grandparent does not. The signature index records `extends` by name for
    /// every file it has seen, which is what crosses that boundary.
    pub(crate) fn parent_class_symbol(&self, class_symbol: SymbolId) -> Option<SymbolId> {
        if let Some(&parent) = self.class_parents.get(&class_symbol) {
            return Some(parent);
        }
        if let Some(parent) = self
            .context
            .symbol_table
            .get_class_super_type(class_symbol)
            .and_then(|ty| self.resolve_type_to_class_symbol(ty))
        {
            return Some(parent);
        }
        let child = self
            .context
            .symbol_table
            .get_symbol(class_symbol)
            .and_then(|s| s.qualified_name.or(Some(s.name)))
            .and_then(|n| self.context.string_interner.get(n))?
            .to_string();
        let index = self.static_sig_index.as_ref()?.clone();
        let parent_name = index.borrow_mut().parent_of(&child)?;
        let short = parent_name.rsplit('.').next().unwrap_or(&parent_name);
        let matches = self.context.symbol_table.find_symbols(|sym| {
            if sym.kind != crate::tast::symbols::SymbolKind::Class {
                return false;
            }
            let qn = sym
                .qualified_name
                .and_then(|q| self.context.string_interner.get(q));
            if qn == Some(parent_name.as_str()) {
                return true;
            }
            qn.is_none() && self.context.string_interner.get(sym.name) == Some(short)
        });
        matches.into_iter().next().map(|s| s.id)
    }

    /// Build the parser-level AST `expr.get()` for deref coercion.
    /// Re-running `lower_expression` on the result re-uses the normal
    /// method-call lowering path so the inner type is recovered through
    /// signature substitution rather than direct `MethodCall` synthesis.
    fn synth_get_call_expr(&self, expr: &Expr) -> Expr {
        let span = expr.span;
        let getter = Expr {
            kind: parser::ExprKind::Field {
                expr: Box::new(expr.clone()),
                field: "get".to_string(),
                is_optional: false,
            },
            span,
        };
        Expr {
            kind: parser::ExprKind::Call {
                expr: Box::new(getter),
                args: Vec::new(),
            },
            span,
        }
    }

    /// Find the `get()` method on an auto-deref wrapper class.
    /// Checks both `class_methods` (user-class compilation unit) and the
    /// class's symbol-table scope (extern classes loaded from BLADE).
    pub(crate) fn find_wrapper_get_method(&self, class_sym: SymbolId) -> Option<SymbolId> {
        let get_name_str = "get";
        if let Some(methods) = self.class_methods.get(&class_sym) {
            for (name, sym, _) in methods {
                if self.context.string_interner.get(*name) == Some(get_name_str) {
                    return Some(*sym);
                }
            }
        }
        // Fallback: extern classes loaded from BLADE register their methods
        // in the class's scope, not in `class_methods`.
        let class_sym_info = self.context.symbol_table.get_symbol(class_sym)?;
        let get_interned = self.context.string_interner.get_id(get_name_str)?;
        let method_sym = self
            .context
            .symbol_table
            .lookup_symbol(class_sym_info.scope_id, get_interned)?;
        if method_sym.kind == crate::tast::symbols::SymbolKind::Function {
            Some(method_sym.id)
        } else {
            None
        }
    }

    /// Fill in known stdlib static method types when only placeholder symbols are available.
    ///
    /// This keeps return types stable even when stdlib class bodies are not fully lowered.
    fn ensure_known_static_method_type(
        &mut self,
        class_symbol: SymbolId,
        method_name: InternedString,
        method_symbol: SymbolId,
    ) {
        let class_name = self
            .context
            .symbol_table
            .get_symbol(class_symbol)
            .and_then(|s| self.context.string_interner.get(s.name));
        let method_name_str = self.context.string_interner.get(method_name);

        // Keep Type.typeof statically typed as Dynamic -> ValueType.
        // Runtime mapping may provide an ordinal-based placeholder signature, but
        // language-level typing must remain ValueType for parity (trace/switch).
        if class_name == Some("Type") && method_name_str == Some("typeof") {
            let dynamic_type = self.context.type_table.borrow().dynamic_type();
            let value_type = self
                .resolve_type_by_name("ValueType")
                .unwrap_or(dynamic_type);
            let should_update = self
                .context
                .symbol_table
                .get_symbol(method_symbol)
                .map(|s| {
                    let current_type = s.type_id;
                    let type_table = self.context.type_table.borrow();
                    match type_table.get(current_type).map(|t| &t.kind) {
                        Some(crate::tast::core::TypeKind::Function {
                            params,
                            return_type,
                            ..
                        }) => {
                            params.len() != 1
                                || params[0] != dynamic_type
                                || *return_type != value_type
                        }
                        _ => true,
                    }
                })
                .unwrap_or(true);

            if should_update {
                let fn_type = self
                    .context
                    .type_table
                    .borrow_mut()
                    .create_function_type(vec![dynamic_type], value_type);
                self.context
                    .symbol_table
                    .update_symbol_type(method_symbol, fn_type);
            }
            return;
        }

        // These extern methods construct arrays of raw String values. If their
        // declaration has only been pre-registered as a placeholder, the call
        // result becomes Dynamic and later Array operations lose the element
        // type (notably join and contains).
        if class_name == Some("Type")
            && matches!(
                method_name_str,
                Some("getInstanceFields" | "getClassFields" | "getEnumConstructs")
            )
        {
            let fn_type = {
                let mut types = self.context.type_table.borrow_mut();
                let arg_type = types.dynamic_type();
                let string_type = types.string_type();
                let result_type = types.create_array_type(string_type);
                types.create_function_type(vec![arg_type], result_type)
            };
            self.context
                .symbol_table
                .update_symbol_type(method_symbol, fn_type);
            return;
        }

        // Macro declarations carry compile-time Expr types; editor call sites
        // use the projected runtime signature even after the method is typed.
        if self
            .context
            .symbol_table
            .get_symbol(method_symbol)
            .is_some_and(|symbol| symbol.flags.contains(crate::tast::SymbolFlags::MACRO))
            && let Some(sig) = self.resolve_declared_method_sig(class_symbol, method_name, true)
        {
            self.apply_declared_sig(method_symbol, &sig);
            return;
        }

        let has_type = self
            .context
            .symbol_table
            .get_symbol(method_symbol)
            .map(|s| s.type_id.is_valid())
            .unwrap_or(false);
        if has_type {
            self.refine_dynamic_static_signature(class_symbol, method_name, method_symbol);
            return;
        }

        // General on-demand signature resolution. A static's declaring file
        // can TAST-lower AFTER a call site that references it (import /
        // convergence ordering), so the symbol resolved here is an untyped
        // pre-registration or placeholder — and an untyped factory return
        // decays the whole downstream chain into guessed dynamic dispatch.
        // Recover the DECLARED signature from the parsed AST via the
        // program-wide sig index (parsing the declaring file on demand if it
        // hasn't been seen yet), mirroring the per-class pre-registration
        // loop in `lower_class_declaration`.
        if let Some(sig) = self.resolve_declared_method_sig(class_symbol, method_name, true) {
            self.apply_declared_sig(method_symbol, &sig);
            self.context
                .symbol_table
                .add_symbol_flags(method_symbol, crate::tast::symbols::SymbolFlags::STATIC);
            return;
        }
    }

    /// Recover annotated positions that were still Dynamic during registration.
    fn refine_dynamic_static_signature(
        &mut self,
        class_symbol: SymbolId,
        method_name: InternedString,
        method_symbol: SymbolId,
    ) {
        let dynamic_type = self.context.type_table.borrow().dynamic_type();
        let Some((mut params, mut ret, effects, labels)) = self
            .context
            .symbol_table
            .get_symbol(method_symbol)
            .and_then(|s| {
                match self
                    .context
                    .type_table
                    .borrow()
                    .get(s.type_id)
                    .map(|t| &t.kind)
                {
                    Some(TypeKind::Function {
                        params,
                        return_type,
                        effects,
                        labels,
                    }) if *return_type == dynamic_type || params.contains(&dynamic_type) => Some((
                        params.clone(),
                        *return_type,
                        effects.clone(),
                        labels.clone(),
                    )),
                    _ => None,
                }
            })
        else {
            return;
        };
        let Some(sig) = self.resolve_declared_method_sig(class_symbol, method_name, true) else {
            return;
        };
        if sig.is_macro {
            self.apply_declared_sig(method_symbol, &sig);
            return;
        }
        if !sig.type_params.is_empty() {
            return;
        }
        let mut changed = false;
        if params.len() == sig.params.len() {
            for (param, hint) in params.iter_mut().zip(&sig.params) {
                if *param == dynamic_type
                    && let Some(hint) = hint
                    && let Ok(declared) = self.lower_type(hint)
                    && declared != dynamic_type
                {
                    *param = declared;
                    changed = true;
                }
            }
        }
        if ret == dynamic_type
            && let Some(hint) = &sig.return_type
            && let Ok(declared) = self.lower_type(hint)
            && declared != dynamic_type
        {
            ret = declared;
            changed = true;
        }
        if !changed {
            return;
        }
        let fn_ty = self
            .context
            .type_table
            .borrow_mut()
            .create_labelled_function_type(params, ret, effects, labels);
        self.context
            .symbol_table
            .update_symbol_type(method_symbol, fn_ty);
        if let Some(symbol) = self.context.symbol_table.get_symbol_mut(method_symbol) {
            symbol
                .flags
                .remove(crate::tast::SymbolFlags::METHOD_PLACEHOLDER);
        }
    }

    /// Lower a declared signature's AST type hints into a function type
    /// (unannotated positions become Dynamic, mirroring the per-class
    /// pre-registration loop) and stamp it on `method_symbol`.
    pub(crate) fn apply_declared_sig(
        &mut self,
        method_symbol: SymbolId,
        sig: &crate::tast::sig_index::StaticMethodSig,
    ) -> TypeId {
        let previous_package = self.context.current_package;
        if sig.is_macro {
            self.context.current_package = None;
            self.set_package_from_parts(&sig.package);
        }
        let dynamic_type = self.context.type_table.borrow().dynamic_type();
        let generic = match self.function_type_parameter_map(&sig.type_params) {
            Ok(map) if !map.is_empty() => {
                self.context.push_type_parameters(map);
                true
            }
            _ => false,
        };
        let param_types: Vec<TypeId> = sig
            .params
            .iter()
            .map(
                |hint| match hint.as_ref().and_then(|hint| sig.runtime_hint(hint)) {
                    Some(t) => self.lower_type(t).unwrap_or(dynamic_type),
                    None => dynamic_type,
                },
            )
            .collect();
        let return_type = match sig
            .return_type
            .as_ref()
            .and_then(|hint| sig.runtime_hint(hint))
        {
            Some(t) => self.lower_type(t).unwrap_or(dynamic_type),
            None => dynamic_type,
        };
        if generic {
            self.context.pop_type_parameters();
        }
        self.context.current_package = previous_package;
        let labels = sig
            .optional
            .iter()
            .zip(&sig.param_names)
            .map(|(&optional, name)| crate::tast::core::FunctionArgLabel {
                name: Some(self.context.intern_string(name)),
                optional,
            })
            .collect();
        let fn_ty = self
            .context
            .type_table
            .borrow_mut()
            .create_labelled_function_type(param_types, return_type, Default::default(), labels);
        self.context
            .symbol_table
            .update_symbol_type(method_symbol, fn_ty);
        if let Some(symbol) = self.context.symbol_table.get_symbol_mut(method_symbol) {
            symbol
                .flags
                .remove(crate::tast::SymbolFlags::METHOD_PLACEHOLDER);
            if sig.is_macro {
                symbol.flags.insert(crate::tast::SymbolFlags::MACRO);
            }
        }
        fn_ty
    }

    /// Resolve a method symbol for a given receiver and method name
    fn resolve_method_symbol(
        &mut self,
        receiver: &TypedExpression,
        method_name: InternedString,
    ) -> SymbolId {
        // Try to resolve method from receiver's type
        match &receiver.kind {
            TypedExpressionKind::This { this_type } => {
                // In an abstract `this` is the underlying value, so its
                // methods answer first (`this.get(i)` in `Vector.get` is
                // `rayzor.Vec.get`, `this.toString()` in `Rest.toString` is
                // Array's); the abstract's own methods only when the
                // underlying has none of that name.
                let in_abstract = self
                    .context
                    .class_context_stack
                    .last()
                    .and_then(|s| self.context.symbol_table.get_symbol(*s))
                    .is_some_and(|s| s.kind == crate::tast::symbols::SymbolKind::Abstract);
                let underlying = if in_abstract {
                    self.resolve_type_to_class_symbol(*this_type)
                } else {
                    None
                };
                if let Some(underlying) = underlying {
                    if let Some(found) = self.resolve_class_method_symbol(underlying, method_name) {
                        return found;
                    }
                }
                // A built-in underlying is left to the receiver-type
                // fallbacks below.
                let own_methods_answer = !in_abstract || underlying.is_some();
                if !own_methods_answer {
                } else if let Some(class_symbol) = self.context.class_context_stack.last() {
                    if let Some(methods) = self.class_methods.get(class_symbol) {
                        if let Some((_, method_symbol, _)) =
                            methods.iter().find(|(name, _, _)| *name == method_name)
                        {
                            return *method_symbol;
                        }
                    }
                }
            }
            TypedExpressionKind::Variable { symbol_id } => {
                // Try to resolve method from variable's type
                if let Some(symbol) = self.context.symbol_table.get_symbol(*symbol_id) {
                    if let Some(class_symbol) = self.resolve_type_to_class_symbol(symbol.type_id) {
                        if let Some(found) =
                            self.resolve_class_method_symbol(class_symbol, method_name)
                        {
                            return found;
                        }
                        // An inherited method is declared by an ancestor, and
                        // every strategy above is keyed on the receiver's own
                        // class. Missing it hands back a placeholder whose type
                        // is unknown, so the call's return type is unresolved --
                        // an Int comes back as a pointer and printing it ends
                        // the process with no output.
                        let mut current = class_symbol;
                        let mut seen: std::collections::BTreeSet<SymbolId> =
                            std::collections::BTreeSet::new();
                        seen.insert(current);
                        while let Some(parent) = self.parent_class_symbol(current) {
                            if !seen.insert(parent) {
                                break; // cyclic `extends`; the type checker reports it
                            }
                            if let Some(found) =
                                self.resolve_class_method_symbol(parent, method_name)
                            {
                                return found;
                            }
                            current = parent;
                        }
                    }
                }
            }
            TypedExpressionKind::MethodCall { .. } | TypedExpressionKind::FunctionCall { .. } => {
                // For method chains like z.mul(z).add(c), the receiver is a MethodCall.
                // We need to infer the type of that expression and resolve the method on it.
                if let Ok(receiver_type) = self.infer_expression_type(&receiver.kind) {
                    if let Some(class_symbol) = self.resolve_type_to_class_symbol(receiver_type) {
                        // Check local class_methods first (classes in this compilation unit)
                        if let Some(methods) = self.class_methods.get(&class_symbol) {
                            if let Some((_, method_symbol, _)) =
                                methods.iter().find(|(name, _, _)| *name == method_name)
                            {
                                return *method_symbol;
                            }
                        }
                        if let Some(method) =
                            self.resolve_class_method_symbol(class_symbol, method_name)
                        {
                            return method;
                        }
                    }
                }
            }
            TypedExpressionKind::New { class_type, .. } => {
                // For `new Complex().method()`, resolve method on the class type
                if let Some(class_symbol) = self.resolve_type_to_class_symbol(*class_type) {
                    if let Some(methods) = self.class_methods.get(&class_symbol) {
                        if let Some((_, method_symbol, _)) =
                            methods.iter().find(|(name, _, _)| *name == method_name)
                        {
                            return *method_symbol;
                        }
                    }
                    if let Some(method) =
                        self.resolve_class_method_symbol(class_symbol, method_name)
                    {
                        return method;
                    }
                }
            }
            _ => {
                // For other receiver types, try general type inference
                if let Ok(receiver_type) = self.infer_expression_type(&receiver.kind) {
                    if let Some(class_symbol) = self.resolve_type_to_class_symbol(receiver_type) {
                        if let Some(methods) = self.class_methods.get(&class_symbol) {
                            if let Some((_, method_symbol, _)) =
                                methods.iter().find(|(name, _, _)| *name == method_name)
                            {
                                return *method_symbol;
                            }
                        }
                        if let Some(method) =
                            self.resolve_class_method_symbol(class_symbol, method_name)
                        {
                            return method;
                        }
                    }
                }
            }
        }

        // A receiver typed by a type parameter constrained to a user class
        // (`T:Node<T>`) has that class's methods, inherited ones included; the
        // call then dispatches on the value's own class like any other.
        let constraints = match self
            .context
            .type_table
            .borrow()
            .get(receiver.expr_type)
            .map(|t| &t.kind)
        {
            Some(TypeKind::TypeParameter { constraints, .. }) => constraints.clone(),
            _ => Vec::new(),
        };
        let user_class = |this: &Self, class: &SymbolId| {
            this.context
                .symbol_table
                .get_symbol(*class)
                .is_some_and(|s| {
                    s.kind == crate::tast::symbols::SymbolKind::Class
                        && !s.flags.contains(SymbolFlags::EXTERN)
                })
        };
        for constraint in constraints {
            let mut current = self.resolve_type_to_class_symbol(constraint);
            let mut seen = std::collections::BTreeSet::new();
            while let Some(class) =
                current.filter(|class| user_class(self, class) && seen.insert(*class))
            {
                if let Some(found) = self.resolve_class_method_symbol(class, method_name) {
                    return found;
                }
                current = self.parent_class_symbol(class);
            }
        }

        // Fallback: Try to resolve using the receiver expression's type
        // (may differ from the variable symbol's type for extern classes).
        // Route through `resolve_class_method_symbol` so the phantom-class
        // fallback (Strategy 4) fires for typedef'd receivers — e.g.
        // `this.bytes.sub(...)` where `bytes:haxe.io.Bytes` resolves to a
        // BLADE phantom Class with no methods and the real `rayzor.Bytes`
        // class holds the method elsewhere. An inherited method is declared by
        // an ancestor, whatever the receiver expression is.
        let mut current = self.resolve_type_to_class_symbol(receiver.expr_type);
        let mut seen = std::collections::BTreeSet::new();
        while let Some(class_symbol) = current.filter(|class| seen.insert(*class)) {
            if let Some(found) = self.resolve_class_method_symbol(class_symbol, method_name) {
                return found;
            }
            current = self.parent_class_symbol(class_symbol);
        }

        // Last resort: scan ALL class_methods for a match by name.
        // This handles extern classes where TypeId is invalid but the method
        // definition symbols have full metadata (qualified_name, native_name, etc.).
        //
        // CRITICAL: when the receiver's type is Dynamic (or otherwise
        // unresolved), exclude the class we're currently lowering from
        // candidates. Class_methods is populated incrementally during
        // lowering — if only the current class's methods are visible at
        // this point, the scan would always return the enclosing function
        // (the "lexical match" trap), producing a silent self-recursive
        // call at runtime. Excluding the enclosing class forces the
        // lookup to either find a real cross-class candidate or fall
        // through to the placeholder path (which gets a qualified name
        // and goes through proper Dynamic dispatch downstream).
        let receiver_is_dynamic = {
            let tt = self.context.type_table.borrow();
            tt.get(receiver.expr_type)
                .map(|t| matches!(t.kind, crate::tast::core::TypeKind::Dynamic))
                .unwrap_or(false)
        };
        let current_class = if receiver_is_dynamic {
            self.context.class_context_stack.last().copied()
        } else {
            None
        };
        {
            // A TYPED receiver extends the lexical-match-trap guard: a lone
            // same-named method on an UNRELATED class must not win either
            // (`gate:Linear` + `.forward` in SwiGLU.hx found only
            // SwiGLU.forward here — Linear lowers later — and the call
            // self-bound into infinite recursion). Only candidates whose
            // class matches the receiver's may enter; none matching falls
            // through to the qualified placeholder below.
            let receiver_bare_for_filter = self
                .get_class_name_for_type(receiver.expr_type)
                .map(|c| c.rsplit('.').next().unwrap_or(&c).to_string());
            let mut found: Option<(SymbolId, SymbolId)> = None; // (class_sym, method_sym)
            let mut ambiguous = false;
            let mut all_matches: Vec<(SymbolId, SymbolId)> = Vec::new();
            for (class_sym, methods) in &self.class_methods {
                if Some(*class_sym) == current_class {
                    continue;
                }
                // The filter only bit when the receiver's class could be
                // named. A builtin cannot -- Array<Int> yields nothing -- so
                // every candidate was admitted and a lone same-named method
                // won by default: declaring `abstract Wrap(Array<Int>)` with
                // a `push` captured EVERY Array.push in the program, and the
                // forwarding body then called itself forever. An unnameable
                // receiver is the case where a name match is least justified,
                // not most. Require the name, and let the qualified
                // placeholder below handle what this cannot resolve.
                let Some(rb) = receiver_bare_for_filter.as_deref() else {
                    continue;
                };
                let owner_bare = self
                    .context
                    .symbol_table
                    .get_symbol(*class_sym)
                    .and_then(|s| self.context.string_interner.get(s.name));
                if owner_bare.is_some_and(|o| o != rb) {
                    continue;
                }
                if let Some((_, method_symbol, _)) =
                    methods.iter().find(|(name, _, _)| *name == method_name)
                {
                    all_matches.push((*class_sym, *method_symbol));
                    if found.is_some() {
                        ambiguous = true;
                    }
                    found = Some((*class_sym, *method_symbol));
                }
            }
            if let Some((_, method_symbol)) = found {
                if !ambiguous {
                    return method_symbol;
                }
                // Ambiguous: try to disambiguate using receiver's class name
                // Get receiver class name from the expression type (may be qualified)
                let receiver_class_name = self.get_class_name_for_type(receiver.expr_type);
                if let Some(ref class_name) = receiver_class_name {
                    // Extract bare name from qualified (e.g., "sys.io.FileOutput" -> "FileOutput")
                    let bare_name = class_name.rsplit('.').next().unwrap_or(class_name);
                    for (class_sym, method_sym) in &all_matches {
                        if let Some(sym) = self.context.symbol_table.get_symbol(*class_sym) {
                            // Match against bare name or qualified name
                            let sym_name = self.context.string_interner.get(sym.name).unwrap_or("");
                            let sym_qname = sym
                                .qualified_name
                                .and_then(|qn| self.context.string_interner.get(qn))
                                .unwrap_or("");
                            if sym_name == bare_name
                                || sym_name == class_name.as_str()
                                || sym_qname == class_name.as_str()
                            {
                                return *method_sym;
                            }
                        }
                    }
                }
            }
        }

        // Create a method symbol placeholder if we can't resolve it
        // Set qualified name based on receiver's class to help MIR disambiguation
        if std::env::var_os("RAYZOR_SYM_DEBUG").is_some() {
            let m = self.context.string_interner.get(method_name).unwrap_or("?");
            let k = self
                .context
                .type_table
                .borrow()
                .get(receiver.expr_type)
                .map(|t| format!("{:?}", t.kind));
            eprintln!(
                "[sym] member-synth {m} recv={} class={:?}",
                k.unwrap_or_default().chars().take(80).collect::<String>(),
                self.get_class_name_for_type(receiver.expr_type)
            );
            for cand in self
                .context
                .symbol_table
                .find_symbols_named(method_name, |s| s.name == method_name)
                .into_iter()
                .take(8)
            {
                let qn = cand
                    .qualified_name
                    .and_then(|q| self.context.string_interner.get(q))
                    .unwrap_or("-");
                eprintln!(
                    "[sym]   cand {:?} kind={:?} qn={qn} type_valid={} scope={:?}",
                    cand.id,
                    cand.kind,
                    cand.type_id.is_valid(),
                    cand.scope_id
                );
            }
        }
        let receiver_symbol = match self
            .context
            .type_table
            .borrow()
            .get(receiver.expr_type)
            .map(|t| &t.kind)
        {
            Some(TypeKind::Class { symbol_id, .. } | TypeKind::Abstract { symbol_id, .. }) => {
                Some(*symbol_id)
            }
            _ => None,
        };
        if let Some(owner) = receiver_symbol.filter(|s| self.incomplete_classes.contains(s))
            && self.incomplete_member_owner.is_none()
        {
            self.incomplete_member_owner = self
                .context
                .symbol_table
                .get_symbol(owner)
                .and_then(|s| s.qualified_name.or(Some(s.name)))
                .and_then(|q| self.context.string_interner.get(q))
                .map(str::to_string);
        }
        let new_symbol = self.context.symbol_table.create_function(method_name);
        if let Some(symbol) = self.context.symbol_table.get_symbol_mut(new_symbol) {
            symbol
                .flags
                .insert(crate::tast::SymbolFlags::METHOD_PLACEHOLDER);
        }
        if let Some(class_name) = self.get_class_name_for_type(receiver.expr_type) {
            let method_name_str = self.context.string_interner.get(method_name).unwrap_or("");
            let qname = format!("{}.{}", class_name, method_name_str);
            let qname_interned = self.context.intern_string(&qname);
            if let Some(sym) = self.context.symbol_table.get_symbol_mut(new_symbol) {
                sym.qualified_name = Some(qname_interned);
            }
        }
        new_symbol
    }

    /// The method `class` itself declares, by exact qualified name.
    pub(crate) fn declared_method_symbol(
        &self,
        class: SymbolId,
        name: InternedString,
    ) -> Option<SymbolId> {
        let class_sym = self.context.symbol_table.get_symbol(class)?;
        let class_name = class_sym
            .qualified_name
            .or(Some(class_sym.name))
            .and_then(|q| self.context.string_interner.get(q))?;
        let expected = format!("{}.{}", class_name, self.context.string_interner.get(name)?);
        self.context
            .symbol_table
            .find_symbols_named(name, |sym| {
                sym.kind == crate::tast::symbols::SymbolKind::Function
                    && sym.name == name
                    && sym
                        .qualified_name
                        .and_then(|q| self.context.string_interner.get(q))
                        == Some(expected.as_str())
            })
            .first()
            .map(|sym| sym.id)
    }

    /// Resolve a method symbol within a specific class context, preferring
    /// qualified-name matching to avoid cross-class collisions on short names.
    pub(crate) fn resolve_class_method_symbol(
        &self,
        class_symbol: SymbolId,
        method_name: InternedString,
    ) -> Option<SymbolId> {
        // Strategy 1: local class_methods table (same lowering instance)
        if let Some(methods) = self.class_methods.get(&class_symbol) {
            if let Some((_, symbol, _)) = methods.iter().find(|(name, _, _)| *name == method_name) {
                return Some(*symbol);
            }
        }

        let class_sym = self.context.symbol_table.get_symbol(class_symbol)?;

        // Strategy 2: exact qualified-name match Class.method
        // A root-package type has no qualified name; its bare name is the path.
        if let (Some(class_qname), Some(method_name_str)) = (
            class_sym
                .qualified_name
                .or(Some(class_sym.name))
                .and_then(|qn| self.context.string_interner.get(qn)),
            self.context.string_interner.get(method_name),
        ) {
            let expected_qname = format!("{}.{}", class_qname, method_name_str);
            // A name no symbol carries was never interned.
            if let Some(expected) = self.context.string_interner.get_id(&expected_qname)
                && let Some(sym) = self
                    .context
                    .symbol_table
                    .find_symbols_named(method_name, |sym| {
                        // A placeholder an earlier attempt made is not the method.
                        sym.kind == crate::tast::symbols::SymbolKind::Function
                            && sym.name == method_name
                            && !sym
                                .flags
                                .contains(crate::tast::SymbolFlags::METHOD_PLACEHOLDER)
                            && sym.qualified_name == Some(expected)
                    })
                    .into_iter()
                    .next()
            {
                return Some(sym.id);
            }

            // Strategy 2b: package-qualified suffix match. A `@:coreType extern
            // abstract` loaded from the stdlib (Atomic/Box/Ptr) carries a BARE
            // class qualified_name (`Atomic`) while its methods are registered
            // with the fully-packaged qname (`rayzor.Atomic.of`). The exact
            // match above misses, leaving the call bound to a typeless
            // placeholder whose return decays to Dynamic. Match a typed Function
            // whose qname ends with `.<class_bare_name>.<method>` so the real
            // pre-typed method is recovered. Restricted to symbols with a valid
            // type so it never prefers a fresh placeholder.
            let class_bare = class_qname.rsplit('.').next().unwrap_or(class_qname);
            let suffix = format!(".{}.{}", class_bare, method_name_str);
            if !self.is_module_private_type(class_symbol)
                && let Some(sym) = self
                    .context
                    .symbol_table
                    .find_symbols_named(method_name, |sym| {
                        sym.kind == crate::tast::symbols::SymbolKind::Function
                            && sym.name == method_name
                            && sym.type_id.is_valid()
                            && sym
                                .qualified_name
                                .and_then(|qn| self.context.string_interner.get(qn))
                                .map(|qn| qn.ends_with(&suffix))
                                .unwrap_or(false)
                    })
                    .into_iter()
                    .next()
            {
                return Some(sym.id);
            }
        }

        // Strategy 3: class scope fallback. A pre-registered class's
        // `scope_id` can be the ROOT scope (no class scope exists until its
        // file lowers), where a same-named static of an UNRELATED class also
        // lives — verify ownership by qualified name before accepting
        // (`Linear.fromQuant` must not resolve to `nue.Embedding.fromQuant`).
        if let Some(sym) = self
            .context
            .symbol_table
            .lookup_symbol(class_sym.scope_id, method_name)
        {
            let owned_elsewhere = (|| {
                let sym_qn = self.context.string_interner.get(sym.qualified_name?)?;
                let class_qn = self
                    .context
                    .string_interner
                    .get(class_sym.qualified_name.unwrap_or(class_sym.name))?;
                let (owner, _) = sym_qn.rsplit_once('.')?;
                let class_bare = class_qn.rsplit('.').next().unwrap_or(class_qn);
                let owner_bare = owner.rsplit('.').next().unwrap_or(owner);
                Some(owner != class_qn && owner_bare != class_bare)
            })()
            .unwrap_or(false);
            if !owned_elsewhere {
                return Some(sym.id);
            }
        }

        // Strategy 4: phantom-class fallback. BLADE can produce a Class symbol
        // for a typedef target whose qualified name embeds the typedef's
        // package (e.g., a `Bytes` Class with qname `haxe.io.Bytes` and an
        // empty scope) while the real underlying class lives elsewhere as
        // another `Bytes` Class with methods registered in its own scope.
        // If the resolved class symbol has no methods of its own, walk the
        // symbol table for ALL same-named classes and pick one whose scope
        // does have this method. A module-private class is none of them:
        // its methods are its own, lowered with its module.
        if self.is_module_private_type(class_symbol) {
            return None;
        }
        let short_class_name = class_sym.name;
        let mut candidates = self
            .context
            .symbol_table
            .find_symbols_named(short_class_name, |s| {
                s.kind == crate::tast::symbols::SymbolKind::Class
                    && s.name == short_class_name
                    && s.id != class_symbol
            });
        candidates.retain(|s| !self.is_module_private_type(s.id));
        candidates.sort_by_key(|s| s.id);
        for cand in candidates {
            if let Some(sym) = self
                .context
                .symbol_table
                .lookup_symbol(cand.scope_id, method_name)
            {
                if sym.kind == crate::tast::symbols::SymbolKind::Function {
                    return Some(sym.id);
                }
            }
        }

        None
    }

    /// Try to find a static extension method in using modules
    /// Returns (class_symbol, method_symbol) if found
    pub(crate) fn find_static_extension_method(
        &mut self,
        method_name: InternedString,
        receiver_type: TypeId,
    ) -> Option<(SymbolId, SymbolId)> {
        // A Dynamic receiver takes only an extension whose first parameter
        // is itself Dynamic, as Haxe's `using_field` does: `d.stringify()`
        // reaches `Json.stringify(v:Dynamic)`, while `d.iterator()` stays a
        // dynamic call rather than becoming `StringTools.iterator(d)`.
        let receiver_is_dynamic = matches!(
            self.context
                .type_table
                .borrow()
                .get(receiver_type)
                .map(|t| &t.kind),
            Some(crate::tast::core::TypeKind::Dynamic)
        );
        let iteration_method = matches!(
            self.context.string_interner.get(method_name),
            Some("iterator" | "keyValueIterator")
        );
        if iteration_method
            && self
                .resolve_type_to_class_symbol(receiver_type)
                .and_then(|symbol| self.resolve_class_method_symbol(symbol, method_name))
                .and_then(|method| self.context.symbol_table.get_symbol(method))
                .is_some_and(|method| {
                    matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(method.type_id)
                            .map(|t| &t.kind),
                        Some(TypeKind::Function { .. })
                    )
                })
        {
            return None;
        }
        let applies = |lowering: &Self, method: SymbolId| -> bool {
            if !receiver_is_dynamic && !iteration_method {
                return true;
            }
            let Some(fn_ty) = lowering
                .context
                .symbol_table
                .get_symbol(method)
                .map(|s| s.type_id)
            else {
                return false;
            };
            let formal = {
                let tt = lowering.context.type_table.borrow();
                match tt.get(fn_ty).map(|t| &t.kind) {
                    Some(TypeKind::Function { params, .. }) => params.first().copied(),
                    _ => None,
                }
            };
            let Some(formal) = formal else {
                return false;
            };
            if receiver_is_dynamic {
                return matches!(
                    lowering
                        .context
                        .type_table
                        .borrow()
                        .get(formal)
                        .map(|t| &t.kind),
                    Some(TypeKind::Dynamic)
                );
            }
            let receiver_symbol = lowering.resolve_type_to_class_symbol(receiver_type);
            if receiver_symbol.is_some()
                && receiver_symbol == lowering.resolve_type_to_class_symbol(formal)
            {
                return true;
            }
            let mut checker = crate::tast::type_checker::TypeChecker::new(
                &lowering.context.type_table,
                &lowering.context.symbol_table,
                &lowering.context.scope_tree,
                &lowering.context.string_interner,
            );
            !matches!(
                checker.check_compatibility(receiver_type, formal),
                crate::tast::type_checker::TypeCompatibility::Incompatible
            )
        };
        // Type-specific extensions include inherited class and interface metadata.
        let mut type_using_names: Vec<InternedString> = Vec::new();
        // A typedef's `@:using` extends values declared with it, nearest alias first.
        {
            let tt = self.context.type_table.borrow();
            let mut ty = receiver_type;
            let mut seen = std::collections::BTreeSet::new();
            while seen.insert(ty) {
                let Some(TypeKind::TypeAlias {
                    symbol_id,
                    target_type,
                    ..
                }) = tt.get(ty).map(|t| &t.kind)
                else {
                    break;
                };
                if let Some(names) = self
                    .context
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|s| self.type_usings.get(&s.name))
                {
                    type_using_names.extend(names.iter().copied());
                }
                ty = *target_type;
            }
        }
        let mut queue: std::collections::VecDeque<_> = self
            .resolve_type_to_class_symbol(receiver_type)
            .into_iter()
            .collect();
        let mut seen = std::collections::BTreeSet::new();
        // A type declared in another module carries its `@:using` in the index.
        let mut indexed_usings: Vec<(InternedString, SymbolId)> = Vec::new();
        while let Some(class) = queue.pop_front() {
            if !seen.insert(class) {
                continue;
            }
            if let Some(symbol) = self.context.symbol_table.get_symbol(class) {
                let has_local_usings = match self.type_usings.get(&symbol.name) {
                    Some(names) => {
                        type_using_names.extend(names.iter().copied());
                        true
                    }
                    None => false,
                };
                let mut declared_usings = Vec::new();
                if let Some(index) = &self.static_sig_index {
                    let name = self
                        .context
                        .string_interner
                        .get(symbol.qualified_name.unwrap_or(symbol.name))
                        .unwrap_or("");
                    if !has_local_usings {
                        declared_usings = index.borrow_mut().usings_of(name);
                    }
                    for interface in index.borrow_mut().interfaces_of(name) {
                        if let Some(symbol) =
                            self.context.symbol_table.all_symbols().find(|symbol| {
                                symbol.kind == crate::tast::SymbolKind::Interface
                                    && self
                                        .context
                                        .string_interner
                                        .get(symbol.qualified_name.unwrap_or(symbol.name))
                                        == Some(interface.as_str())
                            })
                        {
                            queue.push_back(symbol.id);
                        }
                    }
                }
                for using in declared_usings {
                    let qualified = self.context.intern_string(&using);
                    if let Some(target) =
                        self.context.symbol_table.resolve_qualified_name(qualified)
                    {
                        indexed_usings.push((qualified, target));
                    }
                }
            }
            if let Some(parent) = self.parent_class_symbol(class) {
                queue.push_back(parent);
            }
        }
        // The latest `using` takes precedence, as does the later class of a module.
        let late: Vec<(InternedString, SymbolId)> = type_using_names
            .iter()
            .chain(self.unresolved_usings.iter().rev())
            .filter_map(|name| Some((*name, self.resolve_class_like_symbol_by_name(*name)?)))
            .chain(indexed_usings)
            .collect();
        let candidates: Vec<_> = late
            .into_iter()
            .chain(self.using_modules.iter().rev().copied())
            .collect();
        for (_class_name, class_symbol) in candidates {
            if !receiver_is_dynamic
                && !self.extension_constraints_hold(class_symbol, method_name, receiver_type)
            {
                continue;
            }
            // First, check local class_methods (for classes lowered in this instance)
            if let Some(methods) = self.class_methods.get(&class_symbol) {
                for (meth_name, meth_symbol, is_static) in methods {
                    if *meth_name == method_name && *is_static && applies(self, *meth_symbol) {
                        return Some((class_symbol, *meth_symbol));
                    }
                }
            }

            // A static var of function type extends like a static method.
            if let Some(fields) = self.class_fields.get(&class_symbol) {
                for (name, field, is_static) in fields {
                    if *name != method_name || !*is_static {
                        continue;
                    }
                    let function_typed =
                        self.context
                            .symbol_table
                            .get_symbol(*field)
                            .is_some_and(|symbol| {
                                matches!(
                                    self.context
                                        .type_table
                                        .borrow()
                                        .get(symbol.type_id)
                                        .map(|t| &t.kind),
                                    Some(TypeKind::Function { .. })
                                )
                            });
                    if function_typed && applies(self, *field) {
                        return Some((class_symbol, *field));
                    }
                }
            }

            if let Some(method) = self.resolve_class_method_symbol(class_symbol, method_name) {
                if self
                    .context
                    .symbol_table
                    .get_symbol(method)
                    .is_some_and(|symbol| symbol.is_static())
                    && applies(self, method)
                {
                    return Some((class_symbol, method));
                }
            }

            // An extension's declaration can follow the receiver's method body.
            if let Some(signature) =
                self.resolve_declared_method_sig(class_symbol, method_name, true)
            {
                if signature.is_macro {
                    continue;
                }
                let owner = self.context.symbol_table.get_symbol(class_symbol)?;
                let owner_name = self
                    .context
                    .string_interner
                    .get(owner.qualified_name.unwrap_or(owner.name))?;
                let name = self.context.string_interner.get(method_name)?;
                let qualified = self.context.intern_string(&format!("{owner_name}.{name}"));
                let method = self.context.symbol_table.create_function(method_name);
                if let Some(symbol) = self.context.symbol_table.get_symbol_mut(method) {
                    symbol.qualified_name = Some(qualified);
                    symbol.flags.insert(crate::tast::SymbolFlags::STATIC);
                }
                self.apply_declared_sig(method, &signature);
                if applies(self, method) {
                    return Some((class_symbol, method));
                }
            }
        }
        None
    }

    /// Whether the receiver meets the constraints of the type parameters an
    /// extension's first parameter binds: `sorted<T:Float, A:Array<T>>(a:A)`
    /// does not extend `Array<String>`. Read from the declaration; only a
    /// primitive constraint the bound type cannot meet rejects.
    fn extension_constraints_hold(
        &mut self,
        class_symbol: SymbolId,
        method_name: InternedString,
        receiver: TypeId,
    ) -> bool {
        let Some(sig) = self.resolve_declared_method_sig(class_symbol, method_name, true) else {
            return true;
        };
        let Some(Some(first)) = sig.params.first() else {
            return true;
        };
        let mut bound = std::collections::BTreeSet::new();
        // (declared type, the type it binds, whether it is a constraint)
        let mut pending: Vec<(&parser::Type, TypeId, bool)> = vec![(first, receiver, false)];
        while let Some((ty, actual, is_constraint)) = pending.pop() {
            let parser::Type::Path { path, params, .. } = ty else {
                continue;
            };
            if !path.package.is_empty() {
                continue;
            }
            if let Some(param) = sig.type_params.iter().find(|p| p.name == path.name) {
                if params.is_empty() && bound.insert(path.name.as_str()) {
                    pending.extend(param.constraints.iter().map(|c| (c, actual, true)));
                }
                continue;
            }
            let tt = self.context.type_table.borrow();
            let kind = tt.get(actual).map(|t| &t.kind);
            match (path.name.as_str(), kind) {
                ("Array", Some(TypeKind::Array { element_type })) if params.len() == 1 => {
                    pending.push((&params[0], *element_type, is_constraint));
                }
                (want @ ("Int" | "Float" | "Bool" | "String"), Some(kind)) if is_constraint => {
                    let have = match kind {
                        TypeKind::Int => "Int",
                        TypeKind::Float => "Float",
                        TypeKind::Bool => "Bool",
                        TypeKind::String => "String",
                        _ => continue,
                    };
                    if have != want && !(have == "Int" && want == "Float") {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// An array literal passed for `Array<Dynamic>` is that array, and its
    /// elements are boxed when it is built.
    fn retype_dynamic_array_literal(
        &self,
        arg: TypedExpression,
        formal: Option<TypeId>,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let Some(formal_ty) = formal else {
            return arg;
        };
        if !matches!(arg.kind, TypedExpressionKind::ArrayLiteral { .. }) {
            return arg;
        }
        let formal_is_dynamic_array = {
            let tt = self.context.type_table.borrow();
            matches!(
                tt.get(formal_ty).map(|t| &t.kind),
                Some(TypeKind::Array { element_type })
                    if matches!(tt.get(*element_type).map(|t| &t.kind), Some(TypeKind::Dynamic))
            )
        };
        if formal_is_dynamic_array {
            TypedExpression {
                expr_type: formal_ty,
                ..arg
            }
        } else {
            arg
        }
    }

    /// Whether the callee is an extern, or a method of an extern class: the
    /// runtime implements those and reads an argument array's slots raw.
    fn callee_is_extern(&mut self, callee: &Expr) -> bool {
        use crate::tast::symbols::SymbolFlags;
        let is_extern = |slf: &Self, sym: SymbolId| {
            slf.context
                .symbol_table
                .get_symbol(sym)
                .is_some_and(|s| s.flags.contains(SymbolFlags::EXTERN))
        };
        match &callee.kind {
            ExprKind::Field {
                expr: obj, field, ..
            } => {
                let ExprKind::Ident(cls_name) = &obj.kind else {
                    return false;
                };
                let cls_name = self.context.string_interner.intern(cls_name);
                let Some(cls) = self.resolve_class_like_symbol_by_name(cls_name) else {
                    return false;
                };
                if is_extern(self, cls) {
                    return true;
                }
                let method = self.context.string_interner.intern(field);
                self.resolve_class_method_symbol(cls, method)
                    .is_some_and(|m| is_extern(self, m))
            }
            _ => false,
        }
    }

    fn boxing_param_types(&mut self, callee: &Expr) -> Option<Vec<TypeId>> {
        match &callee.kind {
            ExprKind::Ident(name) => {
                let name_interned = self.context.string_interner.intern(name);
                if let Some(sym) = self
                    .context
                    .symbol_table
                    .lookup_symbol(self.context.current_scope, name_interned)
                {
                    if let Some(params) = self.function_param_types_from_symbol(sym.id) {
                        return Some(params);
                    }
                }
                let class_sym = *self.context.class_context_stack.last()?;
                let method_sym = self.resolve_class_method_symbol(class_sym, name_interned)?;
                self.function_param_types_from_symbol(method_sym)
            }
            ExprKind::Field {
                expr: obj, field, ..
            } => {
                if let ExprKind::Ident(cls_name) = &obj.kind {
                    let cls_name_interned = self.context.string_interner.intern(cls_name);
                    let class_sym = self
                        .context
                        .symbol_table
                        .lookup_symbol(self.context.current_scope, cls_name_interned)
                        .filter(|s| s.kind == crate::tast::symbols::SymbolKind::Class)
                        .map(|s| s.id)
                        .or_else(|| self.resolve_class_like_symbol_by_name(cls_name_interned));
                    if let Some(cls_id) = class_sym {
                        let method_name = self.context.string_interner.intern(field);
                        if let Some(method_sym) =
                            self.resolve_class_method_symbol(cls_id, method_name)
                        {
                            return self.function_param_types_from_symbol(method_sym);
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// If `formal` is a genuine `Dynamic` parameter and `arg` is a primitive
    /// VALUE type, wrap `arg` in an implicit cast to Dynamic so it is boxed
    /// during lowering (a raw inline primitive handed to a `Dynamic` param is
    /// read back as a bogus `DynamicValue` and crashes `Std.string`).
    ///
    /// Restricted to primitive value types (Int/Float/Bool) — these are the only
    /// args that genuinely need boxing: stored inline, a raw primitive handed to
    /// a `Dynamic` param is misread as a pointer. Reference types are left raw on
    /// purpose: class/array/enum values are already pointers and are often FFI
    /// handles (SIMD, quant, generics) that must reach the callee unwrapped, and
    /// a raw String is consumed directly by `trace` and similar `Dynamic` sinks.
    /// (Correct String→Dynamic for `Std.string` needs a tagged representation
    /// that those sinks also accept; out of scope here.)
    /// Wrap an argument in the abstract's `@:from` conversion when the formal
    /// parameter is that abstract and the argument is not already one.
    /// `lazy(2)` with `lazy(l:Lazy<A>)` and `@:from static ofConst<T>(c:T)`
    /// must lower as `lazy(ofConst(2))` — without the call, the raw argument
    /// flows into the abstract's representation and whatever consumes it
    /// (`this()` on an abstract over a function type jumps through the
    /// integer 2). The clause form (`from Y`) is representation-compatible
    /// and correctly stays uncoerced.
    /// Whether `ty` is the standard `Any`, which unifies with every type.
    pub(crate) fn is_any_type(&self, ty: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        let symbol = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Abstract { symbol_id, .. }) => *symbol_id,
            _ => return false,
        };
        self.context
            .symbol_table
            .get_symbol(symbol)
            .and_then(|s| self.context.string_interner.get(s.name))
            == Some("Any")
    }

    /// A type parameter, or `Null<>` of one: a type nothing has bound.
    fn is_open_type_param(&self, ty: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        let table = self.context.type_table.borrow();
        let ty = match table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => *inner_type,
            _ => ty,
        };
        matches!(
            table.get(ty).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. })
        )
    }

    /// `a` or `b`, whichever is `Null<>` of the other.
    fn nullable_of_either(&self, a: TypeId, b: TypeId) -> Option<TypeId> {
        use crate::tast::core::TypeKind;
        let table = self.context.type_table.borrow();
        let inner = |ty: TypeId| match table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => Some(*inner_type),
            _ => None,
        };
        if inner(a) == Some(b) {
            Some(a)
        } else if inner(b) == Some(a) {
            Some(b)
        } else {
            None
        }
    }

    /// Dynamic, `Any`, or either made nullable.
    fn is_dynamic_like(&self, ty: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        let ty = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => *inner_type,
            _ => ty,
        };
        let dynamic = matches!(
            self.context.type_table.borrow().get(ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        dynamic || self.is_any_type(ty)
    }

    /// A String handed to an `Any` parameter travels as Dynamic, boxed.
    pub(crate) fn string_as_any(
        &self,
        arg: TypedExpression,
        formal: Option<TypeId>,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let formal_is_any = formal.is_some_and(|f| self.is_any_type(f));
        let tt = self.context.type_table.borrow();
        if !formal_is_any
            || !matches!(
                tt.get(arg.expr_type).map(|t| &t.kind),
                Some(TypeKind::String)
            )
        {
            return arg;
        }
        let dynamic = tt.dynamic_type();
        drop(tt);
        TypedExpression {
            expr_type: dynamic,
            source_location: arg.source_location,
            usage: arg.usage.clone(),
            lifetime_id: arg.lifetime_id,
            metadata: arg.metadata.clone(),
            kind: TypedExpressionKind::Cast {
                expression: Box::new(arg),
                target_type: dynamic,
                cast_kind: CastKind::Implicit,
            },
        }
    }

    /// The key parameter type of the `@:arrayAccess` method `a[i]` calls on
    /// an abstract receiver: the one named `get`, else the first declared.
    pub(crate) fn array_access_key_formal(&self, receiver: TypeId) -> Option<TypeId> {
        use crate::tast::core::TypeKind;
        let table = self.context.type_table.borrow();
        let receiver = Self::resolve_alias_chain(&table, receiver);
        let Some(TypeKind::Abstract { symbol_id, .. }) = table.get(receiver).map(|t| &t.kind)
        else {
            return None;
        };
        let key_of = |symbol: SymbolId| {
            let s = self.context.symbol_table.get_symbol(symbol)?;
            if !s
                .flags
                .contains(crate::tast::symbols::SymbolFlags::ARRAY_ACCESS)
                || s.is_static()
            {
                return None;
            }
            match table.get(s.type_id).map(|t| &t.kind) {
                Some(TypeKind::Function { params, .. }) => params.first().copied(),
                _ => None,
            }
        };
        self.find_wrapper_get_method(*symbol_id)
            .and_then(&key_of)
            .or_else(|| {
                self.class_methods
                    .get(symbol_id)?
                    .iter()
                    .find_map(|(_, symbol, _)| key_of(*symbol))
            })
    }

    /// The conversion methods of an abstract declared in another module, read
    /// from the shared symbol table: the members its declaration flagged, in
    /// its member scope. Abstracts the backend converts natively are left out.
    fn imported_conversion_methods(
        &self,
        abstract_symbol: SymbolId,
        flag: crate::tast::symbols::SymbolFlags,
    ) -> Vec<(SymbolId, InternedString, TypeId)> {
        let Some(owner) = self.context.symbol_table.get_symbol(abstract_symbol) else {
            return Vec::new();
        };
        let native = crate::tast::core::is_haxe_std_type(
            owner,
            &*self.context.string_interner,
            &[
                "Int64", "Int32", "UInt", "Map", "Rest", "Vector", "Any", "Single",
            ],
        );
        let scope = owner.scope_id;
        if native
            || scope == crate::tast::ScopeId::first()
            || scope == crate::tast::ScopeId::invalid()
        {
            return Vec::new();
        }
        self.context
            .symbol_table
            .find_symbols(|symbol| symbol.scope_id == scope && symbol.flags.contains(flag))
            .into_iter()
            .map(|symbol| (symbol.id, symbol.name, symbol.type_id))
            .collect()
    }

    /// `new A(args)` on a `@:multiType` abstract: its static `@:to` taking the
    /// underlying value and then the constructor's arguments builds the value.
    /// `Map` chooses by key type before this and is never matched here.
    pub(crate) fn multitype_construction(
        &self,
        abstract_type: TypeId,
        arguments: &[TypedExpression],
        location: crate::tast::SourceLocation,
    ) -> Option<TypedExpression> {
        use crate::tast::core::TypeKind;
        let (abstract_symbol, type_args) = {
            let table = self.context.type_table.borrow();
            match table
                .get(Self::resolve_alias_chain(&table, abstract_type))
                .map(|t| &t.kind)
            {
                Some(TypeKind::Abstract {
                    symbol_id,
                    type_args,
                    ..
                }) => (*symbol_id, type_args.clone()),
                _ => return None,
            }
        };
        let methods = self.imported_conversion_methods(
            abstract_symbol,
            crate::tast::symbols::SymbolFlags::MULTI_TYPE_TO,
        );
        let declared_params = self
            .context
            .symbol_table
            .get_class_type_params(abstract_symbol)
            .cloned()
            .unwrap_or_default();
        let declared_underlying = self
            .context
            .symbol_table
            .get_symbol(abstract_symbol)
            .and_then(|s| {
                self.context
                    .type_table
                    .borrow()
                    .get(s.type_id)
                    .and_then(|t| match t.kind {
                        TypeKind::Abstract { underlying, .. } => underlying,
                        _ => None,
                    })
            });
        let (method_symbol, underlying, result_type, bindings) = {
            methods.into_iter().find_map(|(method, _, ty)| {
                let kind = self
                    .context
                    .type_table
                    .borrow()
                    .get(ty)
                    .map(|t| t.kind.clone());
                match kind {
                    Some(TypeKind::Function {
                        params,
                        return_type,
                        ..
                    }) if params.len() == arguments.len() + 1
                        && params[1..].iter().zip(arguments).all(|(param, arg)| {
                            self.abstract_source_accepts(*param, arg.expr_type, 0)
                        }) =>
                    {
                        let mut bindings = Vec::new();
                        if let Some(declared) = declared_underlying {
                            self.unify_type_args(declared, params[0], 0, &mut bindings);
                        }
                        // A selected underlying must agree with already bound abstract arguments.
                        for (parameter, actual) in declared_params.iter().zip(&type_args) {
                            let inferred = self.substitute_alias_args(*parameter, &bindings);
                            let table = self.context.type_table.borrow();
                            let inferred = Self::resolve_alias_chain(&table, inferred);
                            let actual = Self::resolve_alias_chain(&table, *actual);
                            let actual_kind = table.get(actual).map(|ty| &ty.kind);
                            if !matches!(actual_kind, Some(TypeKind::TypeParameter { .. }))
                                && inferred != actual
                                && table.get(inferred).map(|ty| &ty.kind) != actual_kind
                            {
                                return None;
                            }
                        }
                        Some((method, params[0], return_type, bindings))
                    }
                    _ => None,
                }
            })?
        };
        let inferred_args: Vec<_> = declared_params
            .iter()
            .enumerate()
            .map(|(index, param)| {
                type_args
                    .get(index)
                    .copied()
                    .unwrap_or_else(|| self.substitute_alias_args(*param, &bindings))
            })
            .collect();
        let abstract_type = self.context.type_table.borrow_mut().create_abstract_type(
            abstract_symbol,
            Some(underlying),
            inferred_args,
        );
        let null = TypedExpression {
            kind: crate::tast::node::TypedExpressionKind::Null,
            expr_type: underlying,
            usage: crate::tast::node::VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: crate::tast::node::ExpressionMetadata::default(),
        };
        let mut call_arguments = Vec::with_capacity(arguments.len() + 1);
        call_arguments.push(null);
        call_arguments.extend(arguments.iter().cloned());
        let call = TypedExpression {
            expr_type: result_type,
            kind: crate::tast::node::TypedExpressionKind::StaticMethodCall {
                class_symbol: abstract_symbol,
                method_symbol,
                arguments: call_arguments,
                type_arguments: Vec::new(),
            },
            usage: crate::tast::node::VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: crate::tast::node::ExpressionMetadata::default(),
        };
        // The converter's class result first takes the declared underlying ABI.
        let underlying_value = TypedExpression {
            expr_type: underlying,
            kind: TypedExpressionKind::Cast {
                expression: Box::new(call),
                target_type: underlying,
                cast_kind: CastKind::Implicit,
            },
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        };
        Some(TypedExpression {
            expr_type: abstract_type,
            kind: TypedExpressionKind::Cast {
                expression: Box::new(underlying_value),
                target_type: abstract_type,
                cast_kind: CastKind::Implicit,
            },
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        })
    }

    /// An imported abstract's `@:from` methods: (method, parameter type).
    /// The type a literal takes where `ty` is expected and `ty` is an abstract
    /// with `@:from function f<T>(v:T):A<T>`: the abstract's argument for T,
    /// as Haxe types the literal against that conversion's parameter.
    pub(crate) fn from_literal_target(&mut self, ty: TypeId) -> Option<TypeId> {
        let (abstract_symbol, args) = {
            let table = self.context.type_table.borrow();
            let ty = Self::resolve_alias_chain(&table, ty);
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract {
                    symbol_id,
                    type_args,
                    ..
                }) if !type_args.is_empty() => (*symbol_id, type_args.clone()),
                _ => return None,
            }
        };
        if !self.abstract_from_methods.contains_key(&abstract_symbol) {
            let imported = self.imported_from_methods(abstract_symbol);
            self.abstract_from_methods.insert(abstract_symbol, imported);
        }
        let table = self.context.type_table.borrow();
        let type_param = |ty: TypeId| match table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::TypeParameter { symbol_id, .. }) => Some(*symbol_id),
            _ => None,
        };
        self.abstract_from_methods[&abstract_symbol]
            .iter()
            .find_map(|&(method, _)| {
                let symbol = self.context.symbol_table.get_symbol(method)?;
                let TypeKind::Function {
                    params,
                    return_type,
                    ..
                } = &table.get(symbol.type_id)?.kind
                else {
                    return None;
                };
                let source = type_param(*params.first()?)?;
                let Some(TypeKind::Abstract {
                    symbol_id,
                    type_args,
                    ..
                }) = table.get(*return_type).map(|t| &t.kind)
                else {
                    return None;
                };
                if *symbol_id != abstract_symbol {
                    return None;
                }
                let index = type_args
                    .iter()
                    .position(|a| type_param(*a) == Some(source))?;
                args.get(index).copied()
            })
    }

    fn imported_from_methods(&self, abstract_symbol: SymbolId) -> Vec<(SymbolId, TypeId)> {
        use crate::tast::core::TypeKind;
        use crate::tast::symbols::SymbolFlags;
        let methods =
            self.imported_conversion_methods(abstract_symbol, SymbolFlags::FROM_CONVERSION);
        let table = self.context.type_table.borrow();
        methods
            .into_iter()
            .filter_map(|(method, _, ty)| match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Function { params, .. }) => params.first().map(|p| (method, *p)),
                _ => None,
            })
            .collect()
    }

    /// The types an imported abstract's `@:to` methods return; an
    /// unannotated `toString` returns String.
    fn imported_to_conversion_types(&self, abstract_symbol: SymbolId) -> Vec<TypeId> {
        use crate::tast::core::TypeKind;
        use crate::tast::symbols::SymbolFlags;
        let methods = self.imported_conversion_methods(abstract_symbol, SymbolFlags::TO_CONVERSION);
        let table = self.context.type_table.borrow();
        methods
            .into_iter()
            .filter_map(|(_, name, ty)| match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Function { return_type, .. }) => {
                    let unannotated = matches!(
                        table.get(*return_type).map(|t| &t.kind),
                        Some(TypeKind::Dynamic)
                    );
                    if unannotated && self.context.string_interner.get(name) == Some("toString") {
                        Some(table.string_type())
                    } else if unannotated {
                        None
                    } else {
                        Some(*return_type)
                    }
                }
                _ => None,
            })
            .collect()
    }

    /// An abstract over an interface holds the interface's value, so a class
    /// instance passed for one is upcast to the interface first.
    pub(crate) fn upcast_to_abstract_interface(
        &self,
        arg: TypedExpression,
        formal: TypeId,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let interface = {
            let tt = self.context.type_table.borrow();
            let formal = Self::resolve_alias_chain(&tt, formal);
            // A generic abstract's instance leaves its underlying type to the
            // declaration.
            let underlying = match tt.get(formal).map(|t| &t.kind) {
                Some(TypeKind::Abstract {
                    underlying: Some(underlying),
                    ..
                }) => Some(*underlying),
                Some(TypeKind::Abstract { symbol_id, .. }) => self
                    .context
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|s| match tt.get(s.type_id).map(|t| &t.kind) {
                        Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                        _ => None,
                    }),
                _ => None,
            }
            .map(|u| Self::resolve_alias_chain(&tt, u));
            let actual = Self::resolve_alias_chain(&tt, arg.expr_type);
            let base = |ty: TypeId| match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::GenericInstance { base_type, .. }) => {
                    tt.get(*base_type).map(|t| &t.kind)
                }
                kind => kind,
            };
            underlying.filter(|u| {
                matches!(base(*u), Some(TypeKind::Interface { .. }))
                    && matches!(base(actual), Some(TypeKind::Class { .. }))
            })
        };
        let Some(interface) = interface else {
            return arg;
        };
        TypedExpression {
            expr_type: interface,
            source_location: arg.source_location,
            usage: arg.usage.clone(),
            lifetime_id: arg.lifetime_id,
            metadata: arg.metadata.clone(),
            kind: TypedExpressionKind::Cast {
                expression: Box::new(arg),
                target_type: interface,
                cast_kind: CastKind::Implicit,
            },
        }
    }

    /// The name of `T` when `v.m()` on `v:T` names a member that none of `T`'s
    /// class, interface or structure constraints declares. Other constraints
    /// (String, Array, abstracts) resolve members elsewhere and give `None`.
    pub(crate) fn type_parameter_missing_member(
        &self,
        receiver: TypeId,
        name: InternedString,
    ) -> Option<String> {
        use crate::tast::core::TypeKind;
        let (param, constraints) = match self
            .context
            .type_table
            .borrow()
            .get(receiver)
            .map(|t| &t.kind)
        {
            Some(TypeKind::TypeParameter {
                symbol_id,
                constraints,
                ..
            }) if !constraints.is_empty() => (*symbol_id, constraints.clone()),
            _ => return None,
        };
        for constraint in constraints {
            let kind = {
                let tt = self.context.type_table.borrow();
                tt.get(Self::resolve_alias_chain(&tt, constraint))
                    .map(|t| t.kind.clone())
            };
            match kind {
                Some(TypeKind::Anonymous { fields }) => {
                    if fields.iter().any(|f| f.name == name) {
                        return None;
                    }
                }
                Some(TypeKind::Class { symbol_id, .. } | TypeKind::Interface { symbol_id, .. }) => {
                    // The constraint and every type above it, by direct parents:
                    // the transitive closure is only built after lowering.
                    let mut pending = vec![symbol_id];
                    let mut seen = std::collections::BTreeSet::new();
                    while let Some(owner) = pending.pop() {
                        if !seen.insert(owner) {
                            continue;
                        }
                        if self.resolve_class_method_symbol(owner, name).is_some()
                            || self.lookup_data_field(owner, name).is_some()
                        {
                            return None;
                        }
                        if let Some(hierarchy) =
                            self.context.symbol_table.get_class_hierarchy(owner)
                        {
                            pending.extend(
                                hierarchy
                                    .superclass
                                    .iter()
                                    .chain(&hierarchy.interfaces)
                                    .chain(&hierarchy.all_supertypes)
                                    .filter_map(|ty| self.resolve_type_to_class_symbol(*ty)),
                            );
                        }
                        pending.extend(self.parent_class_symbol(owner));
                    }
                }
                _ => return None,
            }
        }
        let symbol = self.context.symbol_table.get_symbol(param)?;
        Some(self.context.string_interner.get(symbol.name)?.to_string())
    }

    /// An argument for a parameter whose type, as instantiated, is an
    /// interface (`new Box<IV>(col)`, `box.set(col)`) or Dynamic
    /// (`cell.put(0.5)` on a `Cell<Dynamic>`): a class instance is upcast to
    /// the interface, and any other value is boxed as Dynamic.
    pub(crate) fn coerce_to_instantiated_formal(
        &self,
        arg: TypedExpression,
        formal: Option<TypeId>,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let Some(formal) = formal else {
            return arg;
        };
        let upcast = {
            let tt = self.context.type_table.borrow();
            let target = Self::resolve_alias_chain(&tt, formal);
            let actual = Self::resolve_alias_chain(&tt, arg.expr_type);
            let target_kind = tt.get(target).map(|t| &t.kind);
            let actual_kind = tt.get(actual).map(|t| &t.kind);
            (matches!(target_kind, Some(TypeKind::Interface { .. }))
                && matches!(actual_kind, Some(TypeKind::Class { .. })))
                || (matches!(target_kind, Some(TypeKind::Dynamic))
                    && !matches!(actual_kind, Some(TypeKind::Dynamic) | None))
        };
        if !upcast {
            return arg;
        }
        TypedExpression {
            expr_type: formal,
            source_location: arg.source_location,
            usage: arg.usage.clone(),
            lifetime_id: arg.lifetime_id,
            metadata: arg.metadata.clone(),
            kind: TypedExpressionKind::Cast {
                expression: Box::new(arg),
                target_type: formal,
                cast_kind: CastKind::Implicit,
            },
        }
    }

    /// `upcast_to_abstract_interface` for each argument of a lowered call,
    /// and `coerce_to_instantiated_formal` at a parameter the receiver
    /// instantiates.
    pub(crate) fn upcast_call_args_to_abstract_interfaces(&self, call: &mut TypedExpression) {
        use crate::tast::core::TypeKind;
        let (callee_type, receiver, arguments) = match &mut call.kind {
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => (Some(function.expr_type), None, arguments),
            TypedExpressionKind::MethodCall {
                receiver,
                method_symbol,
                arguments,
                ..
            } => (
                self.context
                    .symbol_table
                    .get_symbol(*method_symbol)
                    .map(|s| s.type_id),
                Some(receiver.expr_type),
                arguments,
            ),
            TypedExpressionKind::StaticMethodCall {
                method_symbol,
                arguments,
                ..
            } => (
                self.context
                    .symbol_table
                    .get_symbol(*method_symbol)
                    .map(|s| s.type_id),
                None,
                arguments,
            ),
            _ => return,
        };
        let Some(callee_type) = callee_type else {
            return;
        };
        let params = {
            let tt = self.context.type_table.borrow();
            match tt
                .get(Self::resolve_alias_chain(&tt, callee_type))
                .map(|t| &t.kind)
            {
                Some(TypeKind::Function { params, .. }) => params.clone(),
                _ => return,
            }
        };
        for (argument, formal) in arguments.iter_mut().zip(params) {
            let taken = std::mem::replace(argument, argument.clone());
            let taken = self.upcast_to_abstract_interface(taken, formal);
            // Only a parameter the receiver binds: a declared interface
            // parameter is already wrapped where the call lowers.
            let instance = receiver
                .filter(|_| {
                    matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(formal)
                            .map(|t| &t.kind),
                        Some(TypeKind::TypeParameter { .. })
                    )
                })
                .map(|receiver| self.substitute_receiver_type(formal, receiver));
            *argument = self.coerce_to_instantiated_formal(taken, instance);
        }
    }

    /// The enum-abstract constant an implicit input conversion can accept.
    pub(crate) fn expected_implicit_constant_type(
        &mut self,
        expected: TypeId,
        name: InternedString,
    ) -> Option<TypeId> {
        let owner = self.abstract_symbol_of(expected)?;
        if !self.abstract_from_methods.contains_key(&owner) {
            let methods = self.imported_from_methods(owner);
            self.abstract_from_methods.insert(owner, methods);
        }
        let methods = self.abstract_from_methods.get(&owner)?.clone();
        let mut found = None;
        for (method, _) in methods {
            let signature = {
                let table = self.context.type_table.borrow();
                let symbol = self.context.symbol_table.get_symbol(method)?;
                match &table.get(symbol.type_id)?.kind {
                    TypeKind::Function {
                        params,
                        return_type,
                        ..
                    } => params.first().map(|source| (*source, *return_type)),
                    _ => None,
                }
            };
            let Some((source, result)) = signature else {
                continue;
            };
            let mut bindings = Vec::new();
            self.unify_type_args(result, expected, 0, &mut bindings);
            if !self.same_type(self.substitute_alias_args(result, &bindings), expected) {
                continue;
            }
            let source = self.substitute_alias_args(source, &bindings);
            let Some(abstract_owner) = self.abstract_symbol_of(source) else {
                continue;
            };
            if !self.context.symbol_table.is_enum_abstract(abstract_owner) {
                continue;
            }
            let has_constant = self
                .class_fields
                .get(&abstract_owner)
                .is_some_and(|fields| {
                    fields.iter().any(|(field, symbol, is_static)| {
                        *field == name
                            && *is_static
                            && self
                                .context
                                .symbol_table
                                .get_symbol(*symbol)
                                .is_some_and(|symbol| symbol.kind != SymbolKind::Function)
                    })
                });
            if has_constant {
                if found.is_some_and(|previous| !self.same_type(previous, source)) {
                    return None;
                }
                found = Some(source);
            }
        }
        found
    }

    pub(crate) fn coerce_arg_via_abstract_from(
        &mut self,
        arg: TypedExpression,
        formal: Option<TypeId>,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let Some(formal_ty) = formal else {
            return arg;
        };
        // `Null<A>` converts as `A` does; a `null` stays null.
        let nullable_abstract = {
            let tt = self.context.type_table.borrow();
            match tt.get(formal_ty).map(|ti| &ti.kind) {
                Some(TypeKind::Optional { inner_type }) => Some(*inner_type),
                _ => None,
            }
        }
        .filter(|inner| self.abstract_symbol_of(*inner).is_some());
        if let Some(inner) = nullable_abstract {
            if matches!(arg.kind, TypedExpressionKind::Null) {
                return arg;
            }
            return self.coerce_arg_via_abstract_from(arg, Some(inner));
        }
        // A conditional converts arm by arm: one arm may already be the
        // abstract while the other needs its `@:from`.
        if matches!(arg.kind, TypedExpressionKind::Conditional { .. })
            && self.abstract_symbol_of(formal_ty).is_some()
        {
            let mut arg = arg;
            let mut converted = false;
            if let TypedExpressionKind::Conditional {
                then_expr,
                else_expr,
                ..
            } = &mut arg.kind
            {
                let value =
                    std::mem::replace(then_expr.as_mut(), super::expr_placeholder(formal_ty));
                let before = value.expr_type;
                **then_expr = self.coerce_arg_via_abstract_from(value, Some(formal_ty));
                converted |= then_expr.expr_type != before;
                if let Some(otherwise) = else_expr {
                    let value =
                        std::mem::replace(otherwise.as_mut(), super::expr_placeholder(formal_ty));
                    let before = value.expr_type;
                    **otherwise = self.coerce_arg_via_abstract_from(value, Some(formal_ty));
                    converted |= otherwise.expr_type != before;
                }
            }
            // Only a conversion makes the conditional the abstract; arms left
            // as they were keep the conditional's own type.
            if converted {
                arg.expr_type = formal_ty;
            }
            return arg;
        }
        if matches!(
            arg.kind,
            TypedExpressionKind::Cast {
                cast_kind: CastKind::Unsafe,
                ..
            }
        ) {
            return self.retype_literal_to(arg, formal_ty);
        }
        let mut arg = self.upcast_to_abstract_interface(arg, formal_ty);
        if let Some(abstract_type) = self.enum_abstract_value_type(&arg) {
            arg.expr_type = abstract_type;
        }
        // The formal's abstract symbol, through generic instantiation.
        let abstract_symbol = {
            let tt = self.context.type_table.borrow();
            let mut resolved = formal_ty;
            let mut hops = 0;
            loop {
                hops += 1;
                if hops > 8 {
                    break None;
                }
                match tt.get(resolved).map(|ti| &ti.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => resolved = *target_type,
                    Some(TypeKind::GenericInstance { base_type, .. }) => resolved = *base_type,
                    Some(TypeKind::Abstract { symbol_id, .. }) => break Some(*symbol_id),
                    // A type written before its module declared the symbol an abstract.
                    Some(TypeKind::Class { symbol_id, .. }) => {
                        break self
                            .context
                            .symbol_table
                            .get_symbol(*symbol_id)
                            .is_some_and(|s| s.kind == crate::tast::symbols::SymbolKind::Abstract)
                            .then_some(*symbol_id);
                    }
                    _ => break None,
                }
            }
        };
        let Some(abstract_symbol) = abstract_symbol else {
            return arg;
        };
        // Already that abstract? No conversion.
        let arg_is_same_abstract = {
            let tt = self.context.type_table.borrow();
            let mut resolved = arg.expr_type;
            let mut hops = 0;
            loop {
                hops += 1;
                if hops > 8 {
                    break false;
                }
                match tt.get(resolved).map(|ti| &ti.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => resolved = *target_type,
                    Some(TypeKind::GenericInstance { base_type, .. }) => resolved = *base_type,
                    Some(TypeKind::Optional { inner_type }) => resolved = *inner_type,
                    Some(TypeKind::Abstract { symbol_id, .. }) => {
                        break *symbol_id == abstract_symbol;
                    }
                    _ => break false,
                }
            }
        };
        // Dynamic unifies with the abstract itself, before any `@:from`.
        let arg_is_dynamic = {
            let tt = self.context.type_table.borrow();
            let mut resolved = arg.expr_type;
            for _ in 0..8 {
                match tt.get(resolved).map(|ti| &ti.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => resolved = *target_type,
                    Some(TypeKind::Optional { inner_type }) => resolved = *inner_type,
                    _ => break,
                }
            }
            matches!(tt.get(resolved).map(|ti| &ti.kind), Some(TypeKind::Dynamic))
        };
        if arg_is_same_abstract
            || arg_is_dynamic
            || self.header_from_accepts(abstract_symbol, arg.expr_type)
        {
            return arg;
        }
        if !self.abstract_from_methods.contains_key(&abstract_symbol) {
            let imported = self.imported_from_methods(abstract_symbol);
            self.abstract_from_methods.insert(abstract_symbol, imported);
        }
        // Method bodies can refine their forward signatures and generic parameters.
        let mut candidates: Vec<_> = {
            let table = self.context.type_table.borrow();
            self.abstract_from_methods[&abstract_symbol]
                .iter()
                .map(|&(method, param)| {
                    let current = self
                        .context
                        .symbol_table
                        .get_symbol(method)
                        .and_then(|symbol| table.get(symbol.type_id))
                        .and_then(|ty| match &ty.kind {
                            TypeKind::Function { params, .. } => params.first().copied(),
                            _ => None,
                        });
                    (method, current.unwrap_or(param))
                })
                .collect()
        };
        if candidates.is_empty() {
            return arg;
        }
        // Prefer the expected instantiation over conversions that infer another one.
        if !self.type_mentions_type_param(&self.context.type_table.borrow(), formal_ty) {
            candidates.sort_by_cached_key(|(method, _)| {
                let result = {
                    let table = self.context.type_table.borrow();
                    self.context
                        .symbol_table
                        .get_symbol(*method)
                        .and_then(|symbol| table.get(symbol.type_id))
                        .and_then(|ty| match ty.kind {
                            TypeKind::Function { return_type, .. } => Some(return_type),
                            _ => None,
                        })
                };
                // `IntoR<String>` is the expected `IntoR<Null<String>>`: Null<T>
                // in a type argument names the same instantiation.
                !result.is_some_and(|result| {
                    let result =
                        self.bind_return_type_params(result, *method, std::slice::from_ref(&arg));
                    self.same_type(result, formal_ty)
                        || same_but_nullable_args(
                            &self.context.type_table.borrow(),
                            result,
                            formal_ty,
                        )
                })
            });
        }
        // With a concrete expected type, a conversion's type parameters bind
        // from it: `Signal<Dynamic>` at `IntoReactive<Dynamic>` is
        // `fromState(Signal<T>)` with T = Dynamic, which a catch-all
        // `fromConst(val:T)` before it must not take.
        let concrete_formal =
            !self.type_mentions_type_param(&self.context.type_table.borrow(), formal_ty);
        let exact = concrete_formal
            .then(|| {
                candidates.iter().find(|(method, param_ty)| {
                    let bare = matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(*param_ty)
                            .map(|t| &t.kind),
                        Some(TypeKind::TypeParameter { .. })
                    );
                    if bare {
                        return false;
                    }
                    let result = {
                        let table = self.context.type_table.borrow();
                        self.context
                            .symbol_table
                            .get_symbol(*method)
                            .and_then(|symbol| table.get(symbol.type_id))
                            .and_then(|ty| match ty.kind {
                                TypeKind::Function { return_type, .. } => Some(return_type),
                                _ => None,
                            })
                    };
                    let Some(result) = result else {
                        return false;
                    };
                    let bindings = self.result_bindings_from_expected(result, formal_ty);
                    if bindings.is_empty() {
                        return false;
                    }
                    let source = self.substitute_alias_args(*param_ty, &bindings);
                    self.same_type(source, arg.expr_type)
                })
            })
            .flatten()
            .map(|&(method, _)| method);
        // Bind generic source parameters before checking the conversion's source.
        let pick = exact.or({
            candidates
                .iter()
                .find(|(method, param_ty)| {
                    // A conversion body cannot implicitly call itself.
                    if self.context.class_context_stack.last() == Some(&abstract_symbol)
                        && self
                            .context
                            .symbol_table
                            .get_symbol(*method)
                            .is_some_and(|symbol| Some(symbol.name) == self.current_method_name)
                    {
                        return false;
                    }
                    if *param_ty == arg.expr_type {
                        return true;
                    }
                    let (source_kind, actual_kind) = {
                        let table = self.context.type_table.borrow();
                        let source = Self::resolve_alias_chain(&table, *param_ty);
                        let actual = Self::resolve_alias_chain(&table, arg.expr_type);
                        (
                            table.get(source).map(|ty| ty.kind.clone()),
                            table.get(actual).map(|ty| ty.kind.clone()),
                        )
                    };
                    match (source_kind, actual_kind) {
                        (Some(TypeKind::TypeParameter { .. } | TypeKind::Dynamic), _) => {
                            return true;
                        }
                        (Some(TypeKind::Function { .. }), Some(TypeKind::Function { .. })) => {}
                        (
                            Some(
                                TypeKind::Class { .. }
                                | TypeKind::Interface { .. }
                                | TypeKind::Enum { .. }
                                | TypeKind::Abstract { .. }
                                | TypeKind::GenericInstance { .. },
                            ),
                            Some(
                                TypeKind::Class { .. }
                                | TypeKind::Interface { .. }
                                | TypeKind::Enum { .. }
                                | TypeKind::Abstract { .. }
                                | TypeKind::GenericInstance { .. },
                            ),
                        ) => {
                            let mut bindings = Vec::new();
                            self.unify_type_args(*param_ty, arg.expr_type, 0, &mut bindings);
                            let source = self.substitute_alias_args(*param_ty, &bindings);
                            return self.abstract_source_accepts(source, arg.expr_type, 0);
                        }
                        // `fromArray<K>(a:Array<K>)`: K binds from the argument,
                        // and the elements must then agree exactly.
                        (Some(TypeKind::Array { .. }), Some(TypeKind::Array { .. })) => {
                            let mut bindings = Vec::new();
                            self.unify_type_args(*param_ty, arg.expr_type, 0, &mut bindings);
                            let source = self.substitute_alias_args(*param_ty, &bindings);
                            let table = self.context.type_table.borrow();
                            let element = |ty| match table
                                .get(Self::resolve_alias_chain(&table, ty))
                                .map(|t| &t.kind)
                            {
                                Some(TypeKind::Array { element_type }) => {
                                    Some(Self::resolve_alias_chain(&table, *element_type))
                                }
                                _ => None,
                            };
                            return match (element(source), element(arg.expr_type)) {
                                (Some(s), Some(a)) => {
                                    s == a
                                        || table.get(s).map(|t| &t.kind)
                                            == table.get(a).map(|t| &t.kind)
                                }
                                _ => false,
                            };
                        }
                        (
                            Some(TypeKind::Anonymous { fields: source }),
                            Some(TypeKind::Anonymous { fields: actual }),
                        ) => {
                            if source.len() != actual.len()
                                || !source.iter().all(|field| {
                                    actual.iter().any(|other| other.name == field.name)
                                })
                            {
                                return false;
                            }
                            let mut bindings = Vec::new();
                            self.unify_type_args(*param_ty, arg.expr_type, 0, &mut bindings);
                            let source = self.substitute_alias_args(*param_ty, &bindings);
                            return self.abstract_source_accepts(source, arg.expr_type, 0);
                        }
                        // A `Null<Float>` passes where a Float is taken, as it unifies.
                        (Some(source), Some(actual)) => {
                            let actual = match actual {
                                TypeKind::Optional { inner_type } => {
                                    let table = self.context.type_table.borrow();
                                    let inner = Self::resolve_alias_chain(&table, inner_type);
                                    table.get(inner).map(|ty| ty.kind.clone()).unwrap_or(actual)
                                }
                                actual => actual,
                            };
                            return std::mem::discriminant(&source)
                                == std::mem::discriminant(&actual)
                                && matches!(
                                    source,
                                    TypeKind::Int
                                        | TypeKind::Float
                                        | TypeKind::Bool
                                        | TypeKind::String
                                );
                        }
                        _ => return false,
                    }
                    let mut bindings = Vec::new();
                    self.unify_type_args(*param_ty, arg.expr_type, 0, &mut bindings);
                    let source = self.substitute_alias_args(*param_ty, &bindings);
                    let table = self.context.type_table.borrow();
                    let source = Self::resolve_alias_chain(&table, source);
                    let actual = Self::resolve_alias_chain(&table, arg.expr_type);
                    match (
                        table.get(source).map(|ty| &ty.kind),
                        table.get(actual).map(|ty| &ty.kind),
                    ) {
                        (
                            Some(TypeKind::Function {
                                params: source,
                                return_type: sr,
                                ..
                            }),
                            Some(TypeKind::Function {
                                params: actual,
                                return_type: ar,
                                ..
                            }),
                        ) => {
                            let same = |source, actual| {
                                let source = Self::resolve_alias_chain(&table, source);
                                let actual = Self::resolve_alias_chain(&table, actual);
                                source == actual
                                    || table.get(source).map(|ty| &ty.kind)
                                        == table.get(actual).map(|ty| &ty.kind)
                            };
                            source.len() == actual.len()
                                && source.iter().zip(actual).all(|(s, a)| same(*s, *a))
                                && same(*sr, *ar)
                        }
                        _ => false,
                    }
                })
                .map(|&(method_symbol, _)| method_symbol)
        });
        let Some(method_symbol) = pick else {
            return arg;
        };
        let location = arg.source_location.clone();
        let mut arguments = vec![arg];
        let declared_return = self
            .context
            .symbol_table
            .get_symbol(method_symbol)
            .and_then(|symbol| {
                let table = self.context.type_table.borrow();
                match &table.get(symbol.type_id)?.kind {
                    TypeKind::Function { return_type, .. } => Some(*return_type),
                    _ => None,
                }
            });
        // A concrete expected abstract binds the conversion's parameters
        // first, as Haxe types the call against it: `"h"` at
        // `IntoReactive<Dynamic>` is `fromConst<Dynamic>`, the String boxed.
        let fixed = if concrete_formal {
            declared_return
                .map(|ret| self.result_bindings_from_expected(ret, formal_ty))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let fixes_result = !fixed.is_empty();
        // The argument is the conversion's source: where the expected type
        // binds that parameter to an abstract of its own conversions, the
        // argument would need a second conversion, which Haxe does not chain.
        if fixes_result {
            let source = self
                .context
                .symbol_table
                .get_symbol(method_symbol)
                .and_then(|symbol| {
                    let table = self.context.type_table.borrow();
                    match &table.get(symbol.type_id)?.kind {
                        TypeKind::Function { params, .. } => params.first().copied(),
                        _ => None,
                    }
                });
            if let Some(source) = source {
                let bound = self.substitute_alias_args(source, &fixed);
                // An abstract over a number takes the numbers that convert to it
                // (`Single` takes a `Null<Single>`, a Float, an Int): only an
                // abstract with a conversion of its own would chain.
                let over_number = |ty: TypeId| {
                    let table = self.context.type_table.borrow();
                    match table
                        .get(Self::resolve_alias_chain(&table, ty))
                        .map(|t| &t.kind)
                    {
                        Some(TypeKind::Abstract {
                            underlying: Some(underlying),
                            ..
                        }) => matches!(
                            table
                                .get(Self::resolve_alias_chain(&table, *underlying))
                                .map(|t| &t.kind),
                            Some(TypeKind::Int | TypeKind::Float)
                        ),
                        _ => false,
                    }
                };
                let argument_type = {
                    let table = self.context.type_table.borrow();
                    match table.get(arguments[0].expr_type).map(|t| &t.kind) {
                        Some(TypeKind::Optional { inner_type }) => *inner_type,
                        _ => arguments[0].expr_type,
                    }
                };
                if let Some(bound_abstract) = self.abstract_symbol_of(bound)
                    && bound != source
                    && !over_number(bound)
                    && self.abstract_symbol_of(argument_type) != Some(bound_abstract)
                    && self
                        .abstract_casts
                        .get(&bound_abstract)
                        .is_some_and(|(from, _)| !from.is_empty())
                {
                    return arguments.remove(0);
                }
            }
        }
        let type_arguments = self.infer_call_type_arguments_with_result(
            method_symbol,
            &arguments,
            Some(formal_ty),
            fixed,
            true,
        );
        if fixes_result {
            // This argument is already the implicit conversion's source: it
            // does not take a second one.
            self.coerce_inferred_call_arguments_with(
                method_symbol,
                &type_arguments,
                &mut arguments,
                false,
            );
        }
        // The result the argument infers, which binds a generic formal. A
        // concrete formal that differs from it only by `Null<>` on a type
        // argument takes the formal: a nullable value passes as the plain one.
        let inferred = declared_return
            .map(|ret| self.bind_return_type_params(ret, method_symbol, &arguments))
            .filter(|ty| self.abstract_symbol_of(*ty) == Some(abstract_symbol))
            .unwrap_or(formal_ty);
        let expr_type = {
            let types = self.context.type_table.borrow();
            if fixes_result
                || (!self.type_mentions_type_param(&types, formal_ty)
                    && same_but_nullable_args(&types, inferred, formal_ty))
            {
                formal_ty
            } else {
                inferred
            }
        };
        TypedExpression {
            expr_type,
            kind: crate::tast::node::TypedExpressionKind::StaticMethodCall {
                class_symbol: abstract_symbol,
                method_symbol,
                arguments,
                type_arguments,
            },
            usage: crate::tast::node::VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: crate::tast::node::ExpressionMetadata::default(),
        }
    }

    /// Whether a compound type in the abstract's header `from` list takes
    /// `actual` as it is. Haxe tries those before any `@:from` method.
    fn header_from_accepts(&mut self, abstract_symbol: SymbolId, actual: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        // The `from Y` clauses only: an `@:from` method's source needs its call.
        let Some((from_types, _)) = self
            .context
            .type_table
            .borrow()
            .abstract_declared_casts
            .get(&abstract_symbol)
            .cloned()
        else {
            return false;
        };
        let compound = |kind: Option<&TypeKind>| {
            matches!(
                kind,
                Some(
                    TypeKind::Class { .. }
                        | TypeKind::Interface { .. }
                        | TypeKind::Enum { .. }
                        | TypeKind::GenericInstance { .. }
                )
            )
        };
        from_types.into_iter().any(|from| {
            {
                let table = self.context.type_table.borrow();
                let source = Self::resolve_alias_chain(&table, from);
                let value = Self::resolve_alias_chain(&table, actual);
                if !compound(table.get(source).map(|t| &t.kind))
                    || !compound(table.get(value).map(|t| &t.kind))
                {
                    return false;
                }
            }
            // The header's parameters bind even to a type parameter, such as
            // the one a generic `@:from` body returns `RR<T>` at.
            let mut bindings = Vec::new();
            self.unify_type_args_inner(from, actual, 0, &mut bindings, true);
            let source = self.substitute_alias_args(from, &bindings);
            self.abstract_source_accepts(source, actual, 0)
        })
    }

    /// The abstract a type is, through generic instantiation.
    /// `==` between an abstract and a primitive of another type compares
    /// through the abstract's `@:from` for that primitive.
    pub(crate) fn coerce_eq_operands_via_abstract_from(
        &mut self,
        left: TypedExpression,
        right: TypedExpression,
    ) -> (TypedExpression, TypedExpression) {
        use crate::tast::core::TypeKind;
        let primitive = |this: &Self, ty: TypeId| {
            matches!(
                this.context.type_table.borrow().get(ty).map(|t| &t.kind),
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::String)
            )
        };
        let (lt, rt) = (left.expr_type, right.expr_type);
        if self.abstract_symbol_of(lt).is_some() && primitive(self, rt) {
            let right = self.coerce_arg_via_abstract_from(right, Some(lt));
            return (left, right);
        }
        if self.abstract_symbol_of(rt).is_some() && primitive(self, lt) {
            let left = self.coerce_arg_via_abstract_from(left, Some(rt));
            return (left, right);
        }
        (left, right)
    }

    /// `T.f(args)` on a class or enum without its own `f`, through a type's
    /// `@:using` extension taking the type as a value: `Ext.f(T, args)`.
    fn type_value_extension_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        span: parser::Span,
    ) -> Option<Expr> {
        let ExprKind::Field {
            expr: owner_expr,
            field,
            ..
        } = &callee.kind
        else {
            return None;
        };
        let owner = match &owner_expr.kind {
            ExprKind::Ident(owner_name) => {
                let owner_interned = self.context.intern_string(owner_name);
                self.resolve_symbol_in_scope_hierarchy(owner_interned)?
            }
            // `pack.Enum` or `Module.Enum`: a type named by its path.
            ExprKind::Field { .. } => {
                fn path(expression: &Expr, parts: &mut Vec<String>) -> Option<()> {
                    match &expression.kind {
                        ExprKind::Ident(name) => parts.push(name.clone()),
                        ExprKind::Field {
                            expr,
                            field,
                            is_optional: false,
                        } => {
                            path(expr, parts)?;
                            parts.push(field.clone());
                        }
                        _ => return None,
                    }
                    Some(())
                }
                let mut parts = Vec::new();
                path(owner_expr, &mut parts)?;
                let first = self.context.intern_string(parts.first()?);
                if self
                    .resolve_symbol_in_scope_hierarchy(first)
                    .and_then(|id| self.context.symbol_table.get_symbol(id))
                    .is_some_and(|symbol| {
                        matches!(
                            symbol.kind,
                            crate::tast::SymbolKind::Variable
                                | crate::tast::SymbolKind::Parameter
                                | crate::tast::SymbolKind::Field
                        )
                    })
                {
                    return None;
                }
                let name = self.context.intern_string(parts.last()?);
                let package: Vec<_> = parts[..parts.len() - 1]
                    .iter()
                    .map(|part| self.context.intern_string(part))
                    .collect();
                let lookup = |lowering: &Self, package: Vec<InternedString>| {
                    lowering
                        .context
                        .namespace_resolver
                        .lookup_symbol(&crate::tast::namespace::QualifiedPath::new(package, name))
                };
                // A module segment names no package: `Module.Enum` is `Enum` of
                // the module's package.
                lookup(self, package.clone()).or_else(|| {
                    let mut package = package;
                    package.pop()?;
                    lookup(self, package)
                })?
            }
            _ => return None,
        };
        let owner_sym = self.context.symbol_table.get_symbol(owner)?;
        let (owner_kind, owner_key) = (owner_sym.kind, owner_sym.name);
        let method = self.context.intern_string(field);
        match owner_kind {
            crate::tast::SymbolKind::Class => {
                if self.resolve_class_method_symbol(owner, method).is_some() {
                    return None;
                }
            }
            crate::tast::SymbolKind::Enum => {
                let variants = self.context.symbol_table.get_enum_variants(owner);
                if variants.into_iter().flatten().any(|v| {
                    self.context
                        .symbol_table
                        .get_symbol(*v)
                        .is_some_and(|s| s.name == method)
                }) {
                    return None;
                }
            }
            _ => return None,
        }
        let extension = self
            .type_usings
            .get(&owner_key)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .find(|ext| {
                self.resolve_class_like_symbol_by_name(*ext)
                    .and_then(|class| self.resolve_class_method_symbol(class, method))
                    .and_then(|m| self.context.symbol_table.get_symbol(m))
                    .is_some_and(|m| m.is_static())
            });
        let mk = |kind| Expr { kind, span };
        let extension = match extension {
            Some(extension) => mk(ExprKind::Ident(
                self.context.string_interner.get(extension)?.to_string(),
            )),
            // Every module is `using haxe.EnumTools`: an enum's own names
            // come first, then the tools' statics take the enum as receiver.
            None if owner_kind == crate::tast::SymbolKind::Enum => mk(ExprKind::Field {
                expr: Box::new(mk(ExprKind::Ident("haxe".to_string()))),
                field: "EnumTools".to_string(),
                is_optional: false,
            }),
            None => return None,
        };
        let mut call_args = vec![(**owner_expr).clone()];
        call_args.extend(args.iter().cloned());
        Some(mk(ExprKind::Call {
            expr: Box::new(mk(ExprKind::Field {
                expr: Box::new(extension),
                field: field.clone(),
                is_optional: false,
            })),
            args: call_args,
        }))
    }

    /// An abstract over an enum that declares no `match` of its own: `.match`
    /// on it is the enum's pattern test.
    fn abstract_over_enum_without_match(&mut self, ty: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        let Some(abs) = self.abstract_symbol_of(ty) else {
            return false;
        };
        let underlying = {
            let tt = self.context.type_table.borrow();
            let mut current = match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                _ => None,
            }
            .or_else(|| tt.resolve_abstract_underlying(abs));
            for _ in 0..4 {
                match current.and_then(|u| tt.get(u)).map(|t| &t.kind) {
                    Some(TypeKind::GenericInstance { base_type, .. }) => current = Some(*base_type),
                    _ => break,
                }
            }
            current.and_then(|u| tt.get(u)).map(|t| t.kind.clone())
        };
        if !matches!(underlying, Some(TypeKind::Enum { .. })) {
            return false;
        }
        let name = self.context.intern_string("match");
        if self.resolve_class_method_symbol(abs, name).is_some() {
            return false;
        }
        let qualified = self
            .context
            .symbol_table
            .get_symbol(abs)
            .and_then(|s| {
                self.context
                    .string_interner
                    .get(s.qualified_name.unwrap_or(s.name))
            })
            .map(str::to_string);
        !qualified.is_some_and(|q| {
            self.static_sig_index
                .as_ref()
                .is_some_and(|index| index.borrow_mut().declares_instance_method(&q, "match"))
        })
    }

    pub(crate) fn abstract_symbol_of(&self, ty: TypeId) -> Option<SymbolId> {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let mut resolved = ty;
        for _ in 0..8 {
            match tt.get(resolved).map(|ti| &ti.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => resolved = *target_type,
                Some(TypeKind::GenericInstance { base_type, .. }) => resolved = *base_type,
                Some(TypeKind::Abstract { symbol_id, .. }) => return Some(*symbol_id),
                _ => return None,
            }
        }
        None
    }

    /// The type a primitive `actual` takes on its way into `abstract_ty`
    /// through a declared `from`: itself, or Float for an Int when only Float
    /// is accepted. None when the abstract takes no such primitive.
    /// Whether one of the abstract's `@:from` conversions takes a `Map`.
    pub(crate) fn abstract_takes_map(&self, abstract_symbol: SymbolId) -> bool {
        use crate::tast::core::TypeKind;
        let Some((sources, _)) = self.abstract_casts.get(&abstract_symbol) else {
            return false;
        };
        let tt = self.context.type_table.borrow();
        // `Map<K, V>` lowers to the `IMap<K, V>` its storage is typed as.
        sources.iter().any(|source| {
            let ty = Self::resolve_alias_chain(&tt, *source);
            let symbol = match tt.get(ty).map(|t| &t.kind) {
                Some(
                    TypeKind::Abstract { symbol_id, .. }
                    | TypeKind::Class { symbol_id, .. }
                    | TypeKind::Interface { symbol_id, .. },
                ) => Some(*symbol_id),
                Some(TypeKind::GenericInstance { base_type, .. }) => {
                    tt.get(*base_type).and_then(|base| match &base.kind {
                        TypeKind::Abstract { symbol_id, .. }
                        | TypeKind::Class { symbol_id, .. }
                        | TypeKind::Interface { symbol_id, .. } => Some(*symbol_id),
                        _ => None,
                    })
                }
                _ => None,
            };
            symbol
                .and_then(|symbol| self.context.symbol_table.get_symbol(symbol))
                .and_then(|symbol| self.context.string_interner.get(symbol.name))
                .is_some_and(|name| matches!(name, "Map" | "IMap"))
        })
    }

    pub(crate) fn abstract_from_source(
        &self,
        abstract_ty: TypeId,
        actual: TypeId,
    ) -> Option<TypeId> {
        use crate::tast::core::TypeKind;
        let symbol = self.abstract_symbol_of(abstract_ty)?;
        let (sources, _) = self.abstract_casts.get(&symbol)?;
        let tt = self.context.type_table.borrow();
        let kind_of = |ty: TypeId| {
            tt.get(Self::resolve_alias_chain(&tt, ty))
                .map(|t| t.kind.clone())
        };
        let accepts = |wanted: &TypeKind| {
            sources.iter().any(|s| {
                kind_of(*s)
                    .is_some_and(|k| std::mem::discriminant(&k) == std::mem::discriminant(wanted))
            })
        };
        match kind_of(actual)? {
            k @ (TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::String)
                if accepts(&k) =>
            {
                Some(actual)
            }
            TypeKind::Int if accepts(&TypeKind::Float) => Some(tt.float_type()),
            _ => None,
        }
    }

    /// Convert an abstract-typed argument when the formal is a concrete type
    /// the abstract implicitly casts to (a `to` clause or an `@:to` method):
    /// `f(meters)` with `f(s:String)` passes `meters` through its `@:to`. The
    /// cast is implicit, and MIR applies the abstract's conversion rule.
    pub(crate) fn coerce_arg_via_abstract_to(
        &mut self,
        arg: TypedExpression,
        formal: Option<TypeId>,
    ) -> TypedExpression {
        let Some(formal_ty) = formal else {
            return arg;
        };
        if matches!(
            arg.kind,
            TypedExpressionKind::Cast {
                cast_kind: CastKind::Unsafe,
                ..
            }
        ) {
            return self.retype_literal_to(arg, formal_ty);
        }
        let Some(abstract_symbol) = self.abstract_symbol_of(arg.expr_type) else {
            return arg;
        };
        if !self.abstract_casts.contains_key(&abstract_symbol)
            && !self.imported_to_types.contains_key(&abstract_symbol)
        {
            let to_types = self.imported_to_conversion_types(abstract_symbol);
            self.imported_to_types.insert(abstract_symbol, to_types);
        }
        let destinations = self
            .abstract_casts
            .get(&abstract_symbol)
            .map(|(_, to_types)| to_types)
            .or_else(|| self.imported_to_types.get(&abstract_symbol))
            .cloned()
            .unwrap_or_default();
        let destinations: Vec<_> = destinations
            .into_iter()
            .map(|ty| self.substitute_receiver_type(ty, arg.expr_type))
            .collect();
        let converts = {
            let table = self.context.type_table.borrow();
            let formal = table.resolve_alias_type(formal_ty);
            destinations.iter().any(|&ty| {
                let ty = table.resolve_alias_type(ty);
                ty == formal || table.get(ty).map(|t| &t.kind) == table.get(formal).map(|t| &t.kind)
            })
        };
        if !converts {
            return arg;
        }
        let location = arg.source_location;
        TypedExpression {
            expr_type: formal_ty,
            kind: TypedExpressionKind::Cast {
                expression: Box::new(arg),
                target_type: formal_ty,
                cast_kind: CastKind::Implicit,
            },
            usage: crate::tast::node::VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: crate::tast::node::ExpressionMetadata::default(),
        }
    }

    fn coerce_arg_to_dynamic_param(
        &mut self,
        arg: TypedExpression,
        formal: Option<TypeId>,
        box_string: bool,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let Some(formal_ty) = formal else {
            return arg;
        };
        let should_box = {
            let tt = self.context.type_table.borrow();
            let formal_is_dyn =
                matches!(tt.get(formal_ty).map(|t| &t.kind), Some(TypeKind::Dynamic));
            formal_is_dyn
                && match tt.get(arg.expr_type).map(|t| &t.kind) {
                    Some(TypeKind::Int) | Some(TypeKind::Float) | Some(TypeKind::Bool) => true,
                    Some(TypeKind::String) => box_string,
                    _ => false,
                }
        };
        if !should_box {
            return arg;
        }
        // Implicit (is_safe) cast so hir_to_mir takes the boxing arm — an Unsafe
        // cast to Dynamic is treated as a no-op reinterpret and would NOT box.
        let loc = arg.source_location;
        let kind = TypedExpressionKind::Cast {
            expression: Box::new(arg),
            target_type: formal_ty,
            cast_kind: CastKind::Implicit,
        };
        let usage = self.determine_variable_usage(&kind);
        let lifetime_id = self.assign_lifetime(&kind, &formal_ty);
        let metadata = self.analyze_expression_metadata(&kind);
        TypedExpression {
            expr_type: formal_ty,
            kind,
            usage,
            lifetime_id,
            source_location: loc,
            metadata,
        }
    }

    pub(crate) fn lower_call_expression(
        &mut self,
        expression: &Expr,
        expr: &Expr,
        args: &[Expr],
    ) -> LoweringResult<TypedExpression> {
        let hint = self
            .call_result_hints
            .iter()
            .rev()
            .find(|(span, _)| *span == expression.span)
            .map(|(_, ty)| *ty);
        let outer = std::mem::replace(&mut self.call_result_hint, hint);
        let lowered = self.lower_call_expression_hinted(expression, expr, args);
        self.call_result_hint = outer;
        lowered
    }

    fn lower_call_expression_hinted(
        &mut self,
        expression: &Expr,
        expr: &Expr,
        args: &[Expr],
    ) -> LoweringResult<TypedExpression> {
        if let Some(callee) = self.overload_callee(expr, args)? {
            let call = Expr {
                kind: ExprKind::Call {
                    expr: Box::new(callee),
                    args: args.to_vec(),
                },
                span: expression.span,
            };
            return self.lower_expression(&call);
        }
        if let Some(callee) = self.generic_method_callee(expr, args)? {
            let call = Expr {
                kind: ExprKind::Call {
                    expr: Box::new(callee),
                    args: args.to_vec(),
                },
                span: expression.span,
            };
            return self.lower_expression(&call);
        }
        if let Some(forwarded) = self.forwarded_static_expression(expr) {
            let call = Expr {
                kind: ExprKind::Call {
                    expr: Box::new(forwarded),
                    args: args.to_vec(),
                },
                span: expression.span,
            };
            return self.lower_expression(&call);
        }
        if let Some(call) = self.type_value_extension_call(expr, args, expression.span) {
            return self.lower_expression(&call);
        }
        // Haxe reads a callee before its arguments: a dynamic method whose
        // arguments may rebind it is called through the binding read first.
        if let ExprKind::Ident(name) = &expr.kind {
            if !args.is_empty() && self.slot_return_known(name) {
                let id = self.context.intern_string(name);
                if let Some(symbol) = self.resolve_symbol_in_scope_hierarchy(id) {
                    if self.is_own_dynamic_method(symbol, name) {
                        if let Some(owner) = self.implicit_owner(symbol, expr.span) {
                            let read = self.dynamic_method_read(owner.as_ref(), name, expr.span);
                            let at = |kind| Expr {
                                kind,
                                span: expression.span,
                            };
                            let bound = at(ExprKind::Block(vec![
                                parser::BlockElement::Expr(at(ExprKind::Var {
                                    name: "__dyn_callee".to_string(),
                                    type_hint: None,
                                    expr: Some(Box::new(read)),
                                    attrs: Default::default(),
                                })),
                                parser::BlockElement::Expr(at(ExprKind::Call {
                                    expr: Box::new(at(ExprKind::Ident("__dyn_callee".to_string()))),
                                    args: args.to_vec(),
                                })),
                            ]));
                            return self.lower_expression(&bound);
                        }
                    }
                }
            }
        }
        if let ExprKind::Ident(alias) = &expr.kind {
            let alias_name = self.context.intern_string(alias);
            let symbol_is_import = self
                .resolve_symbol_in_scope_hierarchy(alias_name)
                .and_then(|id| self.context.symbol_table.get_symbol(id))
                .is_some_and(|symbol| symbol.kind == crate::tast::symbols::SymbolKind::Class);
            if symbol_is_import {
                let mut scope = self.context.current_scope;
                loop {
                    let import_path = self
                        .context
                        .import_resolver
                        .get_imports(scope)
                        .iter()
                        .find(|import| import.alias == Some(alias_name))
                        .map(|import| {
                            import
                                .package_path
                                .package
                                .iter()
                                .chain(std::iter::once(&import.package_path.name))
                                .filter_map(|part| self.context.string_interner.get(*part))
                                .map(str::to_owned)
                                .collect::<Vec<_>>()
                        });
                    if let Some(parts) = import_path {
                        // The imported native function uses the normal static-call ABI.
                        let mapped_static = matches!(
                            parts.join(".").as_str(),
                            "haxe.io.Bytes.fastGet" | "rayzor.Bytes.fastGet"
                        );
                        if mapped_static {
                            let mut qualified = Expr {
                                kind: ExprKind::Ident(parts[0].clone()),
                                span: expr.span,
                            };
                            for part in &parts[1..] {
                                qualified = Expr {
                                    kind: ExprKind::Field {
                                        expr: Box::new(qualified),
                                        field: part.clone(),
                                        is_optional: false,
                                    },
                                    span: expr.span,
                                };
                            }
                            return self.lower_call_expression(expression, &qualified, args);
                        }
                        break;
                    }
                    let Some(parent) = self
                        .context
                        .scope_tree
                        .get_scope(scope)
                        .and_then(|s| s.parent_id)
                    else {
                        break;
                    };
                    scope = parent;
                }
            }
        }

        // A call the expander deferred (its macro body asks the typer a
        // question) is re-expanded HERE, where locals upstream of this site
        // are typed and this lowering can answer as the MacroTyper. The
        // result replaces the call and lowers in its place.
        let macro_key = (expression.span.start, expression.span.end);
        if !self.failed_editor_macros.contains(&macro_key) && !self.deferred_macro_calls.is_empty()
        {
            let key = macro_key;
            if let Some(name) = self.deferred_macro_calls.get(&key).cloned() {
                let expected = self
                    .var_init_expected
                    .filter(|(span, _)| *span == key)
                    .map(|(_, ty)| ty);
                // An argument the macro placed at its own call's position
                // (`@:pos(arg.pos)`) shares the key. While the call expands and
                // its result lowers, that span is the argument, not the call.
                self.deferred_macro_calls.remove(&key);
                let expanded = {
                    let mut typer = super::super::macro_defer::DeferredMacroTyper {
                        lowering: self,
                        receiver: None,
                        expected,
                        inferred: None,
                    };
                    typer.expand_deferred_call(&name, expression)
                };
                let lowered = expanded.map(|result| self.lower_deferred_expansion(&result));
                self.deferred_macro_calls.insert(key, name.clone());
                match lowered {
                    Ok(lowered) => return lowered,
                    Err(e) => {
                        let error = self.deferred_macro_error(&name, e, expression.span);
                        if matches!(error, LoweringError::UnresolvedType { .. }) {
                            return Err(error);
                        }
                        if !self.recover_macro_errors {
                            return Err(error);
                        }
                        if let LoweringError::SemanticError { message, location } = error {
                            self.editor_macro_diagnostics.push(
                                crate::macro_system::MacroDiagnostic::error(message, location),
                            );
                        }
                        self.failed_editor_macros.insert(macro_key);
                    }
                }
            }
        }

        if !self.failed_editor_macros.contains(&macro_key)
            && let Some(name) = self.static_macro_name(expr)
        {
            let expanded = {
                let mut typer = super::super::macro_defer::DeferredMacroTyper {
                    lowering: self,
                    receiver: None,
                    expected: None,
                    inferred: None,
                };
                typer.expand_deferred_call(&name, expression)
            };
            match expanded {
                Ok(expanded) => return self.lower_deferred_expansion(&expanded),
                Err(error) => {
                    let error = self.deferred_macro_error(&name, error, expression.span);
                    if matches!(error, LoweringError::UnresolvedType { .. }) {
                        return Err(error);
                    }
                    if !self.recover_macro_errors {
                        return Err(error);
                    }
                    if let LoweringError::SemanticError { message, location } = error {
                        self.editor_macro_diagnostics.push(
                            crate::macro_system::MacroDiagnostic::error(message, location),
                        );
                    }
                    self.failed_editor_macros.insert(macro_key);
                }
            }
        }

        if let Some(expanded) = self.lower_receiver_macro_call(expression, expr, args)? {
            return Ok(expanded);
        }

        // `e.match(pattern)` is sugar for `switch (e) { case pattern: true;
        // default: false; }`. Lowered as an ordinary call the pattern is read
        // as an expression, so `_` resolves as a variable and the call fails
        // with "Cannot find name '_'". `EReg.match(s:String)` is a real method,
        // so only a receiver with no `match` member of its own is desugared.
        if let ExprKind::Field {
            expr: receiver_expr,
            field,
            ..
        } = &expr.kind
        {
            if field == "match" && args.len() == 1 {
                let receiver = self.lower_expression(receiver_expr)?;
                // An enum receiver, or an argument spelling a wildcard, is a
                // pattern. Anything else keeps the method it names -- asking
                // whether the receiver's class declares `match` is not enough,
                // because a stdlib class like `EReg` resolves to nothing in
                // this context and its real `match(s:String)` would be eaten.
                let receiver_is_enum = {
                    let tt = self.context.type_table.borrow();
                    let receiver_type = Self::resolve_alias_chain(&tt, receiver.expr_type);
                    match tt.get(receiver_type).map(|t| &t.kind) {
                        Some(TypeKind::Enum { .. }) => true,
                        Some(TypeKind::Class { symbol_id, .. }) => self
                            .context
                            .symbol_table
                            .get_symbol(*symbol_id)
                            .is_some_and(|s| s.kind == crate::tast::SymbolKind::Enum),
                        _ => false,
                    }
                } || self
                    .abstract_over_enum_without_match(receiver.expr_type);
                if receiver_is_enum || Self::expr_has_wildcard(&args[0]) {
                    if let Some(pattern) = Self::pattern_from_expr(&args[0]) {
                        let span = expression.span;
                        let switch_expr = Expr {
                            kind: ExprKind::Switch {
                                expr: Box::new((**receiver_expr).clone()),
                                cases: vec![parser::haxe_ast::Case {
                                    patterns: vec![pattern],
                                    guard: None,
                                    body: Expr {
                                        kind: ExprKind::Bool(true),
                                        span,
                                    },
                                    span,
                                }],
                                default: Some(Box::new(Expr {
                                    kind: ExprKind::Bool(false),
                                    span,
                                })),
                            },
                            span,
                        };
                        return self.lower_expression(&switch_expr);
                    }
                }
            }
        }

        // Intercept f.bind(args...) before lowering args (args may contain `_` placeholder)
        if let ExprKind::Field {
            expr: receiver_expr,
            field,
            is_optional,
        } = &expr.kind
        {
            if field == "bind" {
                let mut receiver = self.lower_expression(receiver_expr)?;
                // `Null<F>` binds as the function `F` it holds.
                let func_type = {
                    use crate::tast::core::TypeKind;
                    let tt = self.context.type_table.borrow();
                    match tt.get(receiver.expr_type).map(|t| &t.kind) {
                        Some(TypeKind::Optional { inner_type })
                            if matches!(
                                tt.get(*inner_type).map(|t| &t.kind),
                                Some(TypeKind::Function { .. })
                            ) =>
                        {
                            Some(*inner_type)
                        }
                        Some(TypeKind::Function { .. }) => Some(receiver.expr_type),
                        _ => None,
                    }
                };
                let is_func_type = func_type.is_some();
                if let Some(func_type) = func_type {
                    receiver.expr_type = func_type;
                }
                if is_func_type {
                    return self.lower_bind_expression(expression, receiver, args, *is_optional);
                }
                // Not function-typed — fall through to normal method call handling
            }
        }

        // Try to peek the callee's formal parameter types so we can supply
        // expected lambda signatures to untyped function literals like
        // `function(i, n) { ... }` (Phase 1c WorkerPool callback case). This
        // is best-effort: if we can't statically resolve a callee, we just
        // lower args with no hints and the existing behavior applies.
        //
        // Re-entrancy guard: `resolve_callee_*` lowers the receiver, which
        // for a call-valued receiver re-enters here. Suppress nested hint
        // resolution during that lowering so a chain of call receivers stays
        // O(depth) instead of O(2^depth) — otherwise `WorkerPool.parallelRows`
        // and similar bodies hang the compiler. See `suppress_callee_hint`.
        let mut hinted_receiver = None;
        let (expected_param_types, expected_arg_types) = if self.suppress_callee_hint {
            (None, None)
        } else {
            self.suppress_callee_hint = true;
            self.hinted_receiver = None;
            let p = self.resolve_callee_param_types(expr);
            let a = self.resolve_callee_formal_param_types(expr);
            hinted_receiver = self.hinted_receiver.take();
            self.suppress_callee_hint = false;
            (p, a)
        };

        // A function literal bound for a formal written over the callee's
        // type parameters (`sort<T>(a:Array<T>, cmp:T->T->Int)`) takes them
        // as Haxe binds them from the other arguments, so the literal's body
        // types on Int, not on an erased T. Those arguments lower first.
        let is_literal = |e: &Expr| {
            let mut e = e;
            while let ExprKind::Paren(inner) = &e.kind {
                e = inner;
            }
            matches!(e.kind, ExprKind::Function(_) | ExprKind::Arrow { .. })
        };
        let hint_has_type_params = |slf: &Self, hint: &Option<Vec<TypeId>>| {
            hint.as_ref().is_some_and(|ps| {
                let tt = slf.context.type_table.borrow();
                ps.iter().any(|p| slf.type_mentions_type_param(&tt, *p))
            })
        };
        let formal_of = expected_arg_types
            .as_deref()
            .and_then(|formals| self.skipped_optional_formals(expr, args, formals));
        let formal_index = |i: usize| formal_of.as_ref().map_or(i, |m| m[i]);
        let mut generic_literal_positions: Vec<usize> = Vec::new();
        if let Some(ps) = &expected_param_types {
            for (i, arg) in args.iter().enumerate() {
                let hint = ps.get(formal_index(i)).cloned().flatten();
                let generic_formal = expected_arg_types.as_ref().is_some_and(|formals| {
                    formals.get(formal_index(i)).is_some_and(|formal| {
                        self.type_mentions_type_param(&self.context.type_table.borrow(), *formal)
                    })
                });
                if is_literal(arg) && (generic_formal || hint_has_type_params(self, &hint)) {
                    generic_literal_positions.push(i);
                }
            }
        }
        let mut lowered: Vec<Option<TypedExpression>> = vec![None; args.len()];
        let mut converted_macro = false;
        let mut lower_arg = |slf: &mut Self,
                             i: usize,
                             hint: Option<Vec<TypeId>>,
                             bindings: &BTreeMap<SymbolId, TypeId>|
         -> Result<TypedExpression, _> {
            let bound: Vec<_> = bindings.iter().map(|(&symbol, &ty)| (symbol, ty)).collect();
            let arg_type_hint = expected_arg_types
                .as_ref()
                .and_then(|ts| ts.get(formal_index(i)).copied())
                .map(|ty| slf.substitute_type_bindings(ty, &bound, false));
            let hint = hint.or_else(|| {
                let table = slf.context.type_table.borrow();
                let ty = Self::resolve_alias_chain(&table, arg_type_hint?);
                match table.get(ty).map(|ty| &ty.kind) {
                    Some(TypeKind::Function { params, .. }) => Some(params.clone()),
                    _ => None,
                }
            });
            if let Some(formal) = arg_type_hint {
                slf.try_bind_inferred_array_to_formal(&args[i], formal);
            }
            slf.expected_lambda_params_stack.push(hint);
            slf.expected_arg_type_stack.push(arg_type_hint);
            // `new Map()` as an argument takes the formal's type arguments.
            let previous_new_hint = slf.context.expected_new_type_hint;
            slf.context.expected_new_type_hint = arg_type_hint;
            // An empty `[]` for a Map formal is the empty-map literal.
            let empty_map = match (&args[i].kind, arg_type_hint) {
                (ExprKind::Array(elements), Some(formal)) if elements.is_empty() => {
                    slf.map_class_name(formal).map(|name| Expr {
                        kind: ExprKind::New {
                            type_path: parser::TypePath {
                                package: Vec::new(),
                                name,
                                sub: None,
                            },
                            params: Vec::new(),
                            args: Vec::new(),
                        },
                        span: args[i].span,
                    })
                }
                _ => None,
            };
            let result = slf
                .lower_value_expression_of(empty_map.as_ref().unwrap_or(&args[i]), arg_type_hint)
                .map(|typed| slf.instantiate_function_reference(typed, arg_type_hint));
            slf.context.expected_new_type_hint = previous_new_hint;
            slf.expected_arg_type_stack.pop();
            slf.expected_lambda_params_stack.pop();
            let typed = result?;
            // A structure literal for a class formal is that class's `@:structInit`.
            let typed = match (&args[i].kind, arg_type_hint) {
                (ExprKind::Object(_), Some(formal))
                    if matches!(
                        slf.context.type_table.borrow().get(formal).map(|t| &t.kind),
                        Some(TypeKind::Class { .. })
                    ) =>
                {
                    slf.retype_literal_to(typed, formal)
                }
                _ => typed,
            };
            if let Some(converted) = slf.lower_macro_from(&args[i], &typed, arg_type_hint)? {
                converted_macro = true;
                Ok(converted)
            } else {
                Ok(typed)
            }
        };
        let mut bindings = BTreeMap::new();
        for i in 0..args.len() {
            if generic_literal_positions.contains(&i) {
                continue;
            }
            let hint = expected_param_types
                .as_ref()
                .and_then(|ps| ps.get(formal_index(i)).cloned())
                .flatten();
            let typed = lower_arg(self, i, hint, &bindings)?;
            if let Some(formal) = expected_arg_types
                .as_ref()
                .and_then(|formals| formals.get(formal_index(i)))
            {
                self.bind_type_params(*formal, typed.expr_type, &mut bindings);
            }
            lowered[i] = Some(typed);
        }
        if !generic_literal_positions.is_empty() {
            for &i in &generic_literal_positions {
                let hint = expected_param_types
                    .as_ref()
                    .and_then(|ps| ps.get(formal_index(i)).cloned())
                    .flatten()
                    .map(|ps| {
                        ps.into_iter()
                            .map(|p| self.substitute_bound_type_params(p, &bindings))
                            .collect::<Vec<_>>()
                    });
                let typed = lower_arg(self, i, hint, &bindings)?;
                // A literal's result binds parameters a later literal's
                // parameters name (`call(() -> "a", v -> ...)`).
                if let Some(formal) = expected_arg_types
                    .as_ref()
                    .and_then(|formals| formals.get(formal_index(i)))
                {
                    self.bind_type_params(*formal, typed.expr_type, &mut bindings);
                }
                lowered[i] = Some(typed);
            }
        }
        let mut arg_exprs: Vec<TypedExpression> = lowered.into_iter().flatten().collect();
        // Conversions bind generic parameters before later arguments are checked.
        if let Some(formals) = &expected_arg_types {
            let mut bindings = BTreeMap::new();
            for (i, argument) in arg_exprs.iter().enumerate() {
                if let Some(formal) = formals.get(formal_index(i)) {
                    self.bind_type_params(*formal, argument.expr_type, &mut bindings);
                }
            }
            if converted_macro {
                let bound: Vec<_> = bindings.into_iter().collect();
                let mut checker = crate::tast::type_checker::TypeChecker::new(
                    self.context.type_table,
                    self.context.symbol_table,
                    self.context.scope_tree,
                    self.context.string_interner,
                );
                for (i, argument) in arg_exprs.iter().enumerate() {
                    let Some(&formal) = formals.get(formal_index(i)) else {
                        continue;
                    };
                    if !self.type_mentions_type_param(&self.context.type_table.borrow(), formal) {
                        continue;
                    }
                    let expected = self.substitute_type_bindings(formal, &bound, false);
                    if matches!(
                        checker.check_compatibility(argument.expr_type, expected),
                        crate::tast::type_checker::TypeCompatibility::Incompatible
                    ) {
                        let render = |ty| {
                            super::super::macro_defer::render_type(
                                ty,
                                self.context.type_table,
                                self.context.symbol_table,
                                self.context.string_interner,
                                0,
                            )
                        };
                        return Err(LoweringError::SemanticError {
                            message: format!(
                                "{} should be {}",
                                render(argument.expr_type),
                                render(expected)
                            ),
                            location: argument.source_location,
                        });
                    }
                }
            }
        }
        // Skipped optional formals travel as null.
        if let Some(map) = &formal_of {
            let location = self.context.create_location_from_span(expr.span);
            let mut placed = Vec::with_capacity(map.last().map_or(0, |l| l + 1));
            for (arg, &f) in arg_exprs.into_iter().zip(map) {
                while placed.len() < f {
                    placed.push(TypedExpression {
                        kind: TypedExpressionKind::Null,
                        expr_type: self.context.type_table.borrow().dynamic_type(),
                        usage: VariableUsage::Copy,
                        lifetime_id: crate::tast::LifetimeId::first(),
                        source_location: location.clone(),
                        metadata: ExpressionMetadata::default(),
                    });
                }
                placed.push(arg);
            }
            arg_exprs = placed;
        }

        let arg_exprs = self.append_pos_infos(arg_exprs, expected_arg_types.as_deref(), expression);

        // Trailing arguments bound for a `...rest` parameter travel as one
        // `haxe.Rest<T>` array; a spread argument already is one.
        let arg_exprs = self.pack_rest_args(arg_exprs, expected_arg_types.as_deref(), expr);

        // Box primitive value-type arguments passed to `Dynamic` parameters.
        // Formal param types come from the import-aware `boxing_param_types`
        // (covers cross-module STATIC calls that the lambda-hint resolver
        // misses), falling back to the already-computed `expected_arg_types`
        // (covers instance method calls and same-module callees). The latter is
        // the UNMODIFIED lambda-hint resolver — reused read-only here so the
        // boxing decision cannot affect closure inference.
        let mut arg_exprs = {
            let boxing_formals = if self.suppress_callee_hint {
                None
            } else {
                self.boxing_param_types(expr)
            };
            if boxing_formals.is_none() && expected_arg_types.is_none() {
                arg_exprs
            } else {
                let callee_is_extern = self.callee_is_extern(expr);
                // Reflection reads its object as a box: a raw String there is
                // indistinguishable from an object.
                let reflect_callee = matches!(&expr.kind, ExprKind::Field { expr: obj, .. }
                    if matches!(&obj.kind, ExprKind::Ident(c) if c == "Reflect"));
                // Type parameters bound by the non-abstract arguments: an
                // abstract argument beside them converts to what they fixed
                // (`eq("1m", meters)` binds T to String and calls `@:to`).

                let formal_at = |i: usize| {
                    boxing_formals
                        .as_ref()
                        .and_then(|f| f.get(i).copied())
                        .or_else(|| expected_arg_types.as_ref().and_then(|f| f.get(i).copied()))
                };
                let mut bindings = BTreeMap::new();
                for (i, a) in arg_exprs.iter().enumerate() {
                    if let Some(formal) = formal_at(i) {
                        let bare_parameter = matches!(
                            self.context
                                .type_table
                                .borrow()
                                .get(formal)
                                .map(|ty| &ty.kind),
                            Some(TypeKind::TypeParameter { .. })
                        );
                        if self.abstract_symbol_of(a.expr_type).is_none() || !bare_parameter {
                            self.bind_type_params(formal, a.expr_type, &mut bindings);
                        }
                    }
                }
                let mut coerced: Vec<TypedExpression> = Vec::with_capacity(arg_exprs.len());
                let bindings: Vec<_> = bindings.into_iter().collect();
                for (i, a) in arg_exprs.into_iter().enumerate() {
                    let formal = formal_at(i)
                        .map(|formal| self.substitute_type_bindings(formal, &bindings, false));
                    let a = self.coerce_arg_via_abstract_to(a, formal);
                    let a = self.coerce_arg_via_abstract_from(a, formal);
                    // A top-level Int argument for a Float formal is left to the
                    // call's own coercion; literals inside structures are retyped.
                    let top_level_int_to_float = {
                        let tt = self.context.type_table.borrow();
                        a.expr_type == tt.int_type() && formal == Some(tt.float_type())
                    };
                    let a = match formal {
                        Some(f) if !top_level_int_to_float => self.retype_literal_to(a, f),
                        _ => a,
                    };
                    let a = if callee_is_extern {
                        a
                    } else {
                        self.retype_dynamic_array_literal(a, formal)
                    };
                    coerced.push(self.coerce_arg_to_dynamic_param(
                        a,
                        formal,
                        reflect_callee && i == 0,
                    ));
                }
                coerced
            }
        };

        // Check if this is a method call (field access being called)
        let kind = match &expr.kind {
            ExprKind::Field {
                expr: obj_expr,
                field,
                is_optional: field_is_optional,
            } => {
                let is_optional_call = *field_is_optional;
                // Check if this is a static method call (Class.method)
                if let ExprKind::Ident(class_name) = &obj_expr.kind {
                    let class_name_interned = self.context.intern_string(class_name);

                    // Try to resolve as a class symbol
                    if let Some(symbol_id) =
                        self.resolve_class_like_symbol_by_name(class_name_interned)
                    {
                        if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                            // Check if this symbol represents a class declaration (not just a variable of class type)
                            // `@:coreType extern abstract` types (Atomic, Box, Ptr) carry
                            // SymbolKind::Abstract; their static methods (Atomic.of, Box.init)
                            // must take the same static-call path as classes so the call keeps
                            // its declared concrete return type (Atomic<T>/Box<T>) instead of
                            // falling through to the instance path and decaying to Dynamic.
                            if symbol.kind == crate::tast::symbols::SymbolKind::Class
                                || symbol.kind == crate::tast::symbols::SymbolKind::Abstract
                            {
                                // This is a class name, so this is a static method call
                                //
                                // For extern classes (Std, Math, Sys, etc.), the type_id may be invalid
                                // because they don't have concrete type definitions in the type table.
                                // In that case, use the symbol_id directly as the class_symbol.
                                let class_symbol = if symbol.type_id == TypeId::invalid() {
                                    // Extern class - use the symbol_id directly
                                    symbol_id
                                } else if let Ok(type_table) = self.context.type_table.try_borrow()
                                {
                                    // Try to get the class symbol from the type table
                                    if let Some(type_info) = type_table.get(symbol.type_id) {
                                        if let crate::tast::core::TypeKind::Class {
                                            symbol_id: ts_symbol,
                                            ..
                                        } = &type_info.kind
                                        {
                                            *ts_symbol
                                        } else {
                                            // Type exists but isn't a Class - use symbol_id as fallback
                                            symbol_id
                                        }
                                    } else {
                                        // Type not in table - use symbol_id as fallback
                                        symbol_id
                                    }
                                } else {
                                    // Can't borrow type table - use symbol_id as fallback
                                    symbol_id
                                };

                                // This is a static method call
                                let method_name = self.context.intern_string(field);

                                if self
                                    .lookup_data_field(class_symbol, method_name)
                                    .is_some_and(|id| {
                                        self.context.symbol_table.get_symbol(id).is_some_and(
                                            |field| {
                                                field.is_static()
                                                    && field.kind
                                                        != crate::tast::SymbolKind::Function
                                            },
                                        )
                                    })
                                {
                                    let function = self.lower_expression(expr)?;
                                    let kind = TypedExpressionKind::FunctionCall {
                                        function: Box::new(function),
                                        arguments: arg_exprs,
                                        type_arguments: Vec::new(),
                                    };
                                    let expr_type = self.infer_expression_type(&kind)?;
                                    let usage = self.determine_variable_usage(&kind);
                                    let lifetime_id = self.assign_lifetime(&kind, &expr_type);
                                    let metadata = self.analyze_expression_metadata(&kind);
                                    return Ok(TypedExpression {
                                        expr_type,
                                        kind,
                                        usage,
                                        lifetime_id,
                                        source_location: self
                                            .context
                                            .span_to_location(&expression.span),
                                        metadata,
                                    });
                                }

                                // Look for the method in this class:
                                // 1. local class_methods
                                // 2. exact qualified-name match
                                // 3. class scope fallback
                                // 4. create placeholder as last resort
                                let method_symbol = {
                                    if let Some(sym) =
                                        self.resolve_class_method_symbol(class_symbol, method_name)
                                    {
                                        sym
                                    } else {
                                        // Strategy 4: create placeholder with qualified name
                                        let new_symbol =
                                            self.context.symbol_table.create_function(method_name);
                                        if let Some(class_sym) =
                                            self.context.symbol_table.get_symbol(class_symbol)
                                        {
                                            if let Some(class_qname) = class_sym
                                                .qualified_name
                                                .and_then(|qn| self.context.string_interner.get(qn))
                                            {
                                                let method_qname = format!(
                                                    "{}.{}",
                                                    class_qname,
                                                    self.context
                                                        .string_interner
                                                        .get(method_name)
                                                        .unwrap_or("")
                                                );
                                                let method_qname_interned =
                                                    self.context.intern_string(&method_qname);
                                                if let Some(sym_mut) = self
                                                    .context
                                                    .symbol_table
                                                    .get_symbol_mut(new_symbol)
                                                {
                                                    sym_mut.qualified_name =
                                                        Some(method_qname_interned);
                                                }
                                            }
                                        }
                                        new_symbol
                                    }
                                };

                                self.ensure_known_static_method_type(
                                    class_symbol,
                                    method_name,
                                    method_symbol,
                                );

                                // Get method return type by extracting it from the Function type
                                // (must be done before arg_exprs is moved into StaticMethodCall)
                                let expr_type = if let Some(symbol) =
                                    self.context.symbol_table.get_symbol(method_symbol)
                                {
                                    let type_table = self.context.type_table.borrow();
                                    if let Some(method_type) = type_table.get(symbol.type_id) {
                                        match &method_type.kind {
                                            crate::tast::core::TypeKind::Function {
                                                params,
                                                return_type,
                                                ..
                                            } => {
                                                let ret = *return_type;
                                                let params_owned = params.clone();
                                                // If return type is a TypeParameter, infer from arguments
                                                if type_table.is_type_parameter(ret) {
                                                    let mut inferred = ret;
                                                    for (i, param_ty) in
                                                        params_owned.iter().enumerate()
                                                    {
                                                        if *param_ty == ret && i < arg_exprs.len() {
                                                            inferred = arg_exprs[i].expr_type;
                                                            break;
                                                        }
                                                    }
                                                    inferred
                                                } else if let Some(ret_info) = type_table.get(ret) {
                                                    // Check if return type has TypeParameter args that need substitution.
                                                    // This handles both GenericInstance (e.g., Array<T>) and Class/Interface
                                                    // types whose definition carries type_args (e.g., Thread<T> stored as
                                                    // Class { type_args: [T] } rather than GenericInstance).
                                                    let (base_type_opt, ret_type_args_opt) = match &ret_info.kind {
                                                        crate::tast::core::TypeKind::GenericInstance {
                                                            base_type,
                                                            type_args: ret_type_args,
                                                            ..
                                                        } => (Some(*base_type), Some(ret_type_args.clone())),
                                                        crate::tast::core::TypeKind::Class {
                                                            type_args: ret_type_args,
                                                            ..
                                                        } | crate::tast::core::TypeKind::Interface {
                                                            type_args: ret_type_args,
                                                            ..
                                                        } if !ret_type_args.is_empty() && ret_type_args.iter().any(|ta| {
                                                            type_table.get(*ta).map_or(false, |info| {
                                                                matches!(info.kind, crate::tast::core::TypeKind::TypeParameter { .. })
                                                            })
                                                        }) => {
                                                            // Class/Interface with unresolved TypeParameter args — treat ret itself as base
                                                            (Some(ret), Some(ret_type_args.clone()))
                                                        }
                                                        _ => (None, None),
                                                    };
                                                    if let (Some(base_type), Some(ret_type_args)) =
                                                        (base_type_opt, ret_type_args_opt)
                                                    {
                                                        let mut subs: Vec<(TypeId, TypeId)> =
                                                            Vec::new();
                                                        for ret_ta in ret_type_args.iter() {
                                                            if let Some(ta_info) =
                                                                type_table.get(*ret_ta)
                                                            {
                                                                if let crate::tast::core::TypeKind::TypeParameter {
                                                                    symbol_id: tp_sym,
                                                                    ..
                                                                } = &ta_info.kind
                                                                {
                                                                    for (pi, param_ty) in params_owned.iter().enumerate() {
                                                                        if pi >= arg_exprs.len() {
                                                                            continue;
                                                                        }
                                                                        let arg_ty = arg_exprs[pi].expr_type;
                                                                        if let Some(concrete) =
                                                                            Self::match_type_param_in_types(
                                                                                *tp_sym,
                                                                                *param_ty,
                                                                                arg_ty,
                                                                                &type_table,
                                                                            )
                                                                        {
                                                                            subs.push((*ret_ta, concrete));
                                                                            break;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }

                                                        if !subs.is_empty() {
                                                            let base_type_val = base_type;
                                                            let new_args: Vec<TypeId> =
                                                                ret_type_args
                                                                    .iter()
                                                                    .map(|ta| {
                                                                        subs.iter()
                                                                            .find(|(old, _)| {
                                                                                old == ta
                                                                            })
                                                                            .map(|(_, new)| *new)
                                                                            .unwrap_or(*ta)
                                                                    })
                                                                    .collect();
                                                            drop(type_table);
                                                            self.context
                                                                .type_table
                                                                .borrow_mut()
                                                                .create_generic_instance(
                                                                    base_type_val,
                                                                    new_args,
                                                                )
                                                        } else {
                                                            ret
                                                        }
                                                    } else {
                                                        ret
                                                    }
                                                } else {
                                                    ret
                                                }
                                            }
                                            _ => symbol.type_id,
                                        }
                                    } else {
                                        symbol.type_id
                                    }
                                } else {
                                    self.context.type_table.borrow().dynamic_type()
                                };
                                let expr_type = self.bind_return_type_params(
                                    expr_type,
                                    method_symbol,
                                    &arg_exprs,
                                );

                                let type_arguments = self
                                    .structural_call_type_arguments(method_symbol, &mut arg_exprs);
                                let expr_type = self.return_type_with_type_args(
                                    method_symbol,
                                    &type_arguments,
                                    expr_type,
                                );
                                let kind = TypedExpressionKind::StaticMethodCall {
                                    class_symbol,
                                    method_symbol,
                                    arguments: arg_exprs,
                                    type_arguments,
                                };

                                let usage = VariableUsage::Copy;
                                let lifetime_id = self.assign_lifetime(&kind, &expr_type);
                                let metadata = self.analyze_expression_metadata(&kind);

                                // Calculate the span for the field name specifically
                                // The field appears after the object expression and a dot
                                let field_span = parser::haxe_ast::Span::new(
                                    obj_expr.span.end + 1, // +1 for the dot
                                    obj_expr.span.end + 1 + field.len(),
                                );

                                return Ok(TypedExpression {
                                    expr_type,
                                    kind,
                                    usage,
                                    lifetime_id,
                                    source_location: self.context.span_to_location(&field_span),
                                    metadata,
                                });
                            }

                            // Check if this is an enum constructor call like MyResult.Ok(42)
                            if symbol.kind == crate::tast::symbols::SymbolKind::Enum {
                                let enum_symbol = symbol_id;
                                let variant_name = self.context.intern_string(field);

                                // Look up the enum variant
                                if let Some(variants) =
                                    self.context.symbol_table.get_enum_variants(enum_symbol)
                                {
                                    for &variant_id in variants {
                                        if let Some(variant_sym) =
                                            self.context.symbol_table.get_symbol(variant_id)
                                        {
                                            if variant_sym.name == variant_name {
                                                // This is an enum constructor call
                                                // Create a func_expr representing the enum variant
                                                let mut func_expr = TypedExpression {
                                                    expr_type: variant_sym.type_id,
                                                    kind: TypedExpressionKind::Variable {
                                                        symbol_id: variant_id,
                                                    },
                                                    usage: VariableUsage::Borrow,
                                                    lifetime_id: crate::tast::LifetimeId::first(),
                                                    source_location: self.context.create_location(),
                                                    metadata: ExpressionMetadata::default(),
                                                };

                                                // Instantiate the enum constructor type for proper return type
                                                func_expr = self
                                                    .instantiate_enum_constructor_type(
                                                        variant_id, &arg_exprs, func_expr,
                                                    )?;

                                                let kind = TypedExpressionKind::FunctionCall {
                                                    function: Box::new(func_expr),
                                                    arguments: arg_exprs,
                                                    type_arguments: Vec::new(),
                                                };

                                                let expr_type =
                                                    self.infer_expression_type(&kind)?;
                                                let usage = self.determine_variable_usage(&kind);
                                                let lifetime_id =
                                                    self.assign_lifetime(&kind, &expr_type);
                                                let metadata =
                                                    self.analyze_expression_metadata(&kind);

                                                return Ok(TypedExpression {
                                                    expr_type,
                                                    kind,
                                                    usage,
                                                    lifetime_id,
                                                    source_location: self
                                                        .context
                                                        .span_to_location(&expression.span),
                                                    metadata,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Handle multi-segment qualified static method calls
                // e.g., haxe.io.Bytes.alloc(8), sys.io.File.getContent(path)
                // extract_qualified_path recursively collects dotted path segments
                fn extract_qualified_path_for_call(expr: &parser::Expr) -> Option<Vec<String>> {
                    match &expr.kind {
                        ExprKind::Ident(name) => Some(vec![name.clone()]),
                        ExprKind::Field {
                            expr: inner_expr,
                            field,
                            ..
                        } => {
                            let mut path = extract_qualified_path_for_call(inner_expr)?;
                            path.push(field.clone());
                            Some(path)
                        }
                        _ => None,
                    }
                }

                if let Some(qualified_parts) = extract_qualified_path_for_call(obj_expr) {
                    if qualified_parts.len() >= 2 {
                        // qualified_parts = ["haxe", "io", "Bytes"], field = "alloc"
                        let class_name = qualified_parts.last().unwrap();
                        let class_name_interned = self.context.intern_string(class_name);
                        let qualified_class_name = qualified_parts.join(".");
                        let qualified_class_interned =
                            self.context.intern_string(&qualified_class_name);

                        // Build QualifiedPath for namespace resolver
                        let package_interned: Vec<_> = qualified_parts[..qualified_parts.len() - 1]
                            .iter()
                            .map(|p| self.context.intern_string(p))
                            .collect();
                        let qpath = crate::tast::namespace::QualifiedPath::new(
                            package_interned,
                            class_name_interned,
                        );

                        // Try to resolve the class
                        let symbol_id_opt = self
                            .context
                            .namespace_resolver
                            .lookup_symbol(&qpath)
                            .or_else(|| {
                                self.context
                                    .symbol_table
                                    .lookup_symbol(
                                        crate::tast::ScopeId::first(),
                                        qualified_class_interned,
                                    )
                                    .map(|s| s.id)
                            })
                            .or_else(|| {
                                self.resolve_symbol_in_scope_hierarchy(qualified_class_interned)
                            })
                            .or_else(|| {
                                self.resolve_class_like_symbol_by_name(class_name_interned)
                            });

                        // `haxe.macro.ExprDef.EConst(..)`: a qualified enum's constructor.
                        if let Some(symbol_id) = symbol_id_opt
                            && self
                                .context
                                .symbol_table
                                .get_symbol(symbol_id)
                                .is_some_and(|s| s.kind == crate::tast::symbols::SymbolKind::Enum)
                        {
                            let variant_name = self.context.intern_string(field);
                            let variant = self
                                .context
                                .symbol_table
                                .get_enum_variants(symbol_id)
                                .and_then(|variants| {
                                    variants.iter().copied().find(|v| {
                                        self.context
                                            .symbol_table
                                            .get_symbol(*v)
                                            .is_some_and(|s| s.name == variant_name)
                                    })
                                });
                            if let Some(variant_id) = variant {
                                let variant_type = self
                                    .context
                                    .symbol_table
                                    .get_symbol(variant_id)
                                    .map(|s| s.type_id)
                                    .unwrap_or_else(|| {
                                        self.context.type_table.borrow().dynamic_type()
                                    });
                                let func_expr = TypedExpression {
                                    expr_type: variant_type,
                                    kind: TypedExpressionKind::Variable {
                                        symbol_id: variant_id,
                                    },
                                    usage: VariableUsage::Borrow,
                                    lifetime_id: crate::tast::LifetimeId::first(),
                                    source_location: self.context.create_location(),
                                    metadata: ExpressionMetadata::default(),
                                };
                                let func_expr = self.instantiate_enum_constructor_type(
                                    variant_id, &arg_exprs, func_expr,
                                )?;
                                let kind = TypedExpressionKind::FunctionCall {
                                    function: Box::new(func_expr),
                                    arguments: arg_exprs,
                                    type_arguments: Vec::new(),
                                };
                                let expr_type = self.infer_expression_type(&kind)?;
                                let usage = self.determine_variable_usage(&kind);
                                let lifetime_id = self.assign_lifetime(&kind, &expr_type);
                                let metadata = self.analyze_expression_metadata(&kind);
                                return Ok(TypedExpression {
                                    expr_type,
                                    kind,
                                    usage,
                                    lifetime_id,
                                    source_location: self
                                        .context
                                        .span_to_location(&expression.span),
                                    metadata,
                                });
                            }
                        }
                        if let Some(symbol_id) = symbol_id_opt {
                            if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                                // For TypeAlias, resolve through the alias chain to find
                                // the underlying class (e.g., haxe.io.Bytes -> rayzor.Bytes)
                                // For TypeAlias, resolve through alias chain to find underlying class
                                let (resolved_symbol_id, resolved_kind) = if symbol.kind
                                    == crate::tast::symbols::SymbolKind::TypeAlias
                                {
                                    // Extract placeholder name if target is unresolved
                                    let (resolved_type, placeholder_name) = {
                                        let type_table = self.context.type_table.borrow();
                                        let resolved =
                                            Self::resolve_alias_chain(&type_table, symbol.type_id);
                                        let ph_name = type_table.get(resolved).and_then(|ti| {
                                            if let crate::tast::core::TypeKind::Placeholder {
                                                name,
                                            } = &ti.kind
                                            {
                                                self.context
                                                    .string_interner
                                                    .get(*name)
                                                    .map(|s| s.to_string())
                                            } else {
                                                None
                                            }
                                        });
                                        (resolved, ph_name)
                                    };

                                    if let Some(ref ph_name) = placeholder_name {
                                        // TypeAlias target is unresolved — try to find
                                        // the class by the placeholder name in scope
                                        let ph_interned = self.context.intern_string(ph_name);
                                        let target_sym_id_opt = self
                                            .resolve_symbol_in_scope_hierarchy(ph_interned)
                                            .or_else(|| {
                                                // For qualified names (e.g. "rayzor.Bytes"), split
                                                // into package + short name and look up via namespace
                                                if ph_name.contains('.') {
                                                    let parts: Vec<&str> =
                                                        ph_name.rsplitn(2, '.').collect();
                                                    if parts.len() == 2 {
                                                        let class_name = parts[0];
                                                        let package_str = parts[1];
                                                        let pkg_parts: Vec<InternedString> =
                                                            package_str
                                                                .split('.')
                                                                .map(|p| {
                                                                    self.context.intern_string(p)
                                                                })
                                                                .collect();
                                                        let class_int =
                                                            self.context.intern_string(class_name);
                                                        let qp = crate::tast::namespace::QualifiedPath::new(pkg_parts.clone(), class_int);
                                                        if let Some(sid) = self.context.namespace_resolver.lookup_symbol(&qp) {
                                                            return Some(sid);
                                                        }
                                                        // Also try short name in root scope
                                                        if let Some(sym) = self.context.symbol_table.lookup_symbol(ScopeId::first(), class_int) {
                                                            return Some(sym.id);
                                                        }
                                                    }
                                                    None
                                                } else {
                                                    None
                                                }
                                            });
                                        if let Some(target_sym_id) = target_sym_id_opt {
                                            if let Some(target_sym) =
                                                self.context.symbol_table.get_symbol(target_sym_id)
                                            {
                                                if target_sym.kind
                                                    == crate::tast::symbols::SymbolKind::Class
                                                {
                                                    (target_sym_id, target_sym.kind)
                                                } else {
                                                    // Found but not a class — trigger loading
                                                    return Err(LoweringError::UnresolvedType {
                                                        type_name: ph_name.clone(),
                                                        location: self
                                                            .context
                                                            .create_location_from_span(
                                                                expression.span,
                                                            ),
                                                    });
                                                }
                                            } else {
                                                return Err(LoweringError::UnresolvedType {
                                                    type_name: ph_name.clone(),
                                                    location: self
                                                        .context
                                                        .create_location_from_span(expression.span),
                                                });
                                            }
                                        } else {
                                            // Not in scope — trigger on-demand loading
                                            return Err(LoweringError::UnresolvedType {
                                                type_name: ph_name.clone(),
                                                location: self
                                                    .context
                                                    .create_location_from_span(expression.span),
                                            });
                                        }
                                    } else {
                                        // Target resolved — check if it's a Class
                                        let type_table = self.context.type_table.borrow();
                                        if let Some(type_info) = type_table.get(resolved_type) {
                                            if let crate::tast::core::TypeKind::Class {
                                                symbol_id: class_sym,
                                                ..
                                            } = &type_info.kind
                                            {
                                                let kind = self
                                                    .context
                                                    .symbol_table
                                                    .get_symbol(*class_sym)
                                                    .map(|s| s.kind)
                                                    .unwrap_or(symbol.kind);
                                                (*class_sym, kind)
                                            } else {
                                                (symbol_id, symbol.kind)
                                            }
                                        } else {
                                            (symbol_id, symbol.kind)
                                        }
                                    }
                                } else {
                                    (symbol_id, symbol.kind)
                                };

                                // An abstract's statics are called the same way
                                // (`haxe.Int64.fromFloat`), as the one-segment
                                // form above already allows.
                                if matches!(
                                    resolved_kind,
                                    crate::tast::symbols::SymbolKind::Class
                                        | crate::tast::symbols::SymbolKind::Abstract
                                ) {
                                    // Resolved the qualified class — now handle as static method call
                                    let class_symbol = if let Ok(type_table) =
                                        self.context.type_table.try_borrow()
                                    {
                                        if let Some(type_info) = self
                                            .context
                                            .symbol_table
                                            .get_symbol(resolved_symbol_id)
                                            .and_then(|s| type_table.get(s.type_id))
                                        {
                                            if let crate::tast::core::TypeKind::Class {
                                                symbol_id: ts_symbol,
                                                ..
                                            } = &type_info.kind
                                            {
                                                *ts_symbol
                                            } else {
                                                resolved_symbol_id
                                            }
                                        } else {
                                            resolved_symbol_id
                                        }
                                    } else {
                                        resolved_symbol_id
                                    };

                                    let method_name = self.context.intern_string(field);

                                    let method_symbol = {
                                        if let Some(sym) = self
                                            .resolve_class_method_symbol(class_symbol, method_name)
                                        {
                                            sym
                                        } else {
                                            let new_symbol = self
                                                .context
                                                .symbol_table
                                                .create_function(method_name);
                                            if let Some(class_sym) =
                                                self.context.symbol_table.get_symbol(class_symbol)
                                            {
                                                if let Some(class_qname) =
                                                    class_sym.qualified_name.and_then(|qn| {
                                                        self.context.string_interner.get(qn)
                                                    })
                                                {
                                                    let method_qname = format!(
                                                        "{}.{}",
                                                        class_qname,
                                                        self.context
                                                            .string_interner
                                                            .get(method_name)
                                                            .unwrap_or("")
                                                    );
                                                    let method_qname_interned =
                                                        self.context.intern_string(&method_qname);
                                                    if let Some(sym_mut) = self
                                                        .context
                                                        .symbol_table
                                                        .get_symbol_mut(new_symbol)
                                                    {
                                                        sym_mut.qualified_name =
                                                            Some(method_qname_interned);
                                                    }
                                                }
                                            }
                                            new_symbol
                                        }
                                    };

                                    self.ensure_known_static_method_type(
                                        class_symbol,
                                        method_name,
                                        method_symbol,
                                    );

                                    let expr_type = if let Some(symbol) =
                                        self.context.symbol_table.get_symbol(method_symbol)
                                    {
                                        let type_table = self.context.type_table.borrow();
                                        if let Some(method_type) = type_table.get(symbol.type_id) {
                                            match &method_type.kind {
                                                crate::tast::core::TypeKind::Function {
                                                    return_type,
                                                    params,
                                                    ..
                                                } => {
                                                    let ret = *return_type;
                                                    let params_owned = params.clone();
                                                    if type_table.is_type_parameter(ret) {
                                                        let mut inferred = ret;
                                                        for (i, param_ty) in
                                                            params_owned.iter().enumerate()
                                                        {
                                                            if *param_ty == ret
                                                                && i < arg_exprs.len()
                                                            {
                                                                inferred = arg_exprs[i].expr_type;
                                                                break;
                                                            }
                                                        }
                                                        inferred
                                                    } else {
                                                        ret
                                                    }
                                                }
                                                _ => symbol.type_id,
                                            }
                                        } else {
                                            symbol.type_id
                                        }
                                    } else {
                                        self.context.type_table.borrow().dynamic_type()
                                    };

                                    let expr_type = self.bind_return_type_params(
                                        expr_type,
                                        method_symbol,
                                        &arg_exprs,
                                    );
                                    let type_arguments = self.structural_call_type_arguments(
                                        method_symbol,
                                        &mut arg_exprs,
                                    );
                                    let expr_type = self.return_type_with_type_args(
                                        method_symbol,
                                        &type_arguments,
                                        expr_type,
                                    );
                                    let kind = TypedExpressionKind::StaticMethodCall {
                                        class_symbol,
                                        method_symbol,
                                        arguments: arg_exprs,
                                        type_arguments,
                                    };

                                    let usage = VariableUsage::Copy;
                                    let lifetime_id = self.assign_lifetime(&kind, &expr_type);
                                    let metadata = self.analyze_expression_metadata(&kind);

                                    let field_span = parser::haxe_ast::Span::new(
                                        obj_expr.span.end + 1,
                                        obj_expr.span.end + 1 + field.len(),
                                    );

                                    return Ok(TypedExpression {
                                        expr_type,
                                        kind,
                                        usage,
                                        lifetime_id,
                                        source_location: self.context.span_to_location(&field_span),
                                        metadata,
                                    });
                                }
                            }
                        } else {
                            // Class not found — only return UnresolvedType if the first
                            // segment is a known package prefix. Otherwise fall through
                            // to field access (e.g., a.b.c.process() is field chain, not package)
                            // A type name before the last segment makes it a field chain
                            // (`haxe.EventLoop.main.loop()`), not a package path.
                            let first_part = &qualified_parts[0];
                            let names_a_type_midway = qualified_parts
                                [..qualified_parts.len().saturating_sub(1)]
                                .iter()
                                .any(|p| p.starts_with(|c: char| c.is_ascii_uppercase()));
                            if !names_a_type_midway
                                && matches!(
                                    first_part.as_str(),
                                    "haxe"
                                        | "rayzor"
                                        | "sys"
                                        | "cpp"
                                        | "cs"
                                        | "java"
                                        | "python"
                                        | "lua"
                                        | "eval"
                                        | "neko"
                                        | "hl"
                                        | "flash"
                                )
                            {
                                return Err(LoweringError::UnresolvedType {
                                    type_name: qualified_class_name,
                                    location: self
                                        .context
                                        .create_location_from_span(expression.span),
                                });
                            }
                        }
                    }
                }

                // Not a static call, proceed with instance method call
                let mut receiver_expr = match hinted_receiver.take() {
                    Some((address, lowered)) if address == &**obj_expr as *const Expr as usize => {
                        lowered
                    }
                    _ => self.lower_expression(obj_expr)?,
                };
                receiver_expr.expr_type = self.late_array_alias(receiver_expr.expr_type);
                let method_name = self.context.intern_string(field);

                // Deref coercion (method call): if the receiver is an
                // auto-deref wrapper (`Arc<T>` / `MutexGuard<T>`) and the
                // method doesn't exist on the wrapper itself, transparently
                // rewrite `wrapper.method(args)` as `wrapper.get().method(args)`.
                // Mirrors lower_field_expression's hook — synthesise the
                // parser-level `obj_expr.get()` Call and re-run
                // lower_expression so the standard method-call type
                // inference applies. Now works because cross-file generic
                // class metadata is shared on SymbolTable.
                let should_deref_method = self
                    .resolve_type_to_class_symbol(receiver_expr.expr_type)
                    .map(|class_sym| {
                        // `get` is the deref itself: rewriting it would recurse.
                        if field == "get" || !self.is_auto_deref_wrapper_class(class_sym) {
                            return false;
                        }
                        let on_wrapper = self
                            .class_methods
                            .get(&class_sym)
                            .map(|methods| methods.iter().any(|(n, _, _)| *n == method_name))
                            .unwrap_or(false)
                            || self
                                .context
                                .symbol_table
                                .get_symbol(class_sym)
                                .and_then(|cs| {
                                    self.context
                                        .symbol_table
                                        .lookup_symbol(cs.scope_id, method_name)
                                })
                                .map(|s| s.kind == crate::tast::symbols::SymbolKind::Function)
                                .unwrap_or(false);
                        !on_wrapper
                    })
                    .unwrap_or(false);
                if should_deref_method {
                    let synth = self.synth_get_call_expr(obj_expr);
                    if let Ok(rewritten) = self.lower_expression(&synth) {
                        receiver_expr = rewritten;
                    }
                }

                // Closure-valued data field call: `obj.fieldFn(args)` where
                // `fieldFn` is a *field* of function type (not a method). Lower it
                // as an indirect call through the field value — the same shape as
                // `var f = obj.fieldFn; f(args)`. Dispatching it as a method traps
                // at runtime because there is no method body of that name.
                if let Some(storage) =
                    self.forwarded_method_receiver(receiver_expr.expr_type, method_name)
                {
                    receiver_expr = TypedExpression {
                        expr_type: storage,
                        kind: TypedExpressionKind::Cast {
                            expression: Box::new(receiver_expr.clone()),
                            target_type: storage,
                            // Forwarding exposes storage without requiring a public `to` cast.
                            cast_kind: CastKind::Unsafe,
                        },
                        ..receiver_expr
                    };
                }
                let arg_types: Vec<TypeId> = arg_exprs.iter().map(|a| a.expr_type).collect();
                if let Some((field_sym, fn_type)) = self.resolve_function_typed_field(
                    receiver_expr.expr_type,
                    method_name,
                    &arg_types,
                ) {
                    // A stdlib method on a local arrives here as a
                    // function-typed field; it can still bind the local's T.
                    self.refine_generic_receiver_from_call(&receiver_expr, field_sym, &arg_exprs);
                    let lifetime_id = receiver_expr.lifetime_id;
                    let field_access = TypedExpression {
                        kind: TypedExpressionKind::FieldAccess {
                            object: Box::new(receiver_expr),
                            field_symbol: field_sym,
                            is_optional: is_optional_call,
                        },
                        expr_type: fn_type,
                        usage: VariableUsage::Borrow,
                        lifetime_id,
                        source_location: self.context.span_to_location(&expression.span),
                        metadata: ExpressionMetadata::default(),
                    };
                    let kind = TypedExpressionKind::FunctionCall {
                        function: Box::new(field_access),
                        arguments: arg_exprs,
                        type_arguments: Vec::new(),
                    };
                    let expr_type = self.infer_expression_type(&kind)?;
                    let usage = self.determine_variable_usage(&kind);
                    let lifetime_id = self.assign_lifetime(&kind, &expr_type);
                    let metadata = self.analyze_expression_metadata(&kind);
                    return Ok(TypedExpression {
                        expr_type,
                        kind,
                        usage,
                        lifetime_id,
                        source_location: self.context.span_to_location(&expression.span),
                        metadata,
                    });
                }

                // A structure's function-typed var is called through its value,
                // before any method or extension of that name.
                if let Some(fn_type) =
                    self.structure_function_field(receiver_expr.expr_type, method_name)
                {
                    let field_sym = self.context.symbol_table.create_field(method_name);
                    self.context
                        .symbol_table
                        .update_symbol_type(field_sym, fn_type);
                    let lifetime_id = receiver_expr.lifetime_id;
                    let field_access = TypedExpression {
                        kind: TypedExpressionKind::FieldAccess {
                            object: Box::new(receiver_expr),
                            field_symbol: field_sym,
                            is_optional: is_optional_call,
                        },
                        expr_type: fn_type,
                        usage: VariableUsage::Borrow,
                        lifetime_id,
                        source_location: self.context.span_to_location(&expression.span),
                        metadata: ExpressionMetadata::default(),
                    };
                    let kind = TypedExpressionKind::FunctionCall {
                        function: Box::new(field_access),
                        arguments: arg_exprs,
                        type_arguments: Vec::new(),
                    };
                    let expr_type = self.infer_expression_type(&kind)?;
                    let usage = self.determine_variable_usage(&kind);
                    let lifetime_id = self.assign_lifetime(&kind, &expr_type);
                    let metadata = self.analyze_expression_metadata(&kind);
                    return Ok(TypedExpression {
                        expr_type,
                        kind,
                        usage,
                        lifetime_id,
                        source_location: self.context.span_to_location(&expression.span),
                        metadata,
                    });
                }

                // First, try to resolve as a regular method on the receiver
                let method_symbol = self.resolve_method_symbol(&receiver_expr, method_name);
                // `using` makes the static an extension: `div(a, b).toInt()`.
                if self.static_through_abstract_instance(&receiver_expr, method_symbol)
                    && self
                        .find_static_extension_method(method_name, receiver_expr.expr_type)
                        .is_none()
                {
                    return Err(LoweringError::SemanticError {
                        message: format!(
                            "Invalid call to static function {} through abstract instance",
                            self.context.string_interner.get(method_name).unwrap_or("")
                        ),
                        location: self.context.span_to_location(&expression.span),
                    });
                }
                self.refine_generic_receiver_from_call(&receiver_expr, method_symbol, &arg_exprs);

                // A declaration's typed signature takes precedence over extensions.
                let is_placeholder = self
                    .context
                    .symbol_table
                    .get_symbol(method_symbol)
                    .map(|s| {
                        s.is_static()
                            || s.flags
                                .contains(crate::tast::SymbolFlags::METHOD_PLACEHOLDER)
                            || !matches!(
                                self.context
                                    .type_table
                                    .borrow()
                                    .get(s.type_id)
                                    .map(|ty| &ty.kind),
                                Some(TypeKind::Function { .. })
                            )
                    })
                    .unwrap_or(false);

                let static_owner = self
                    .context
                    .symbol_table
                    .get_symbol(method_symbol)
                    .filter(|method| method.is_static())
                    .and_then(|_| self.class_value_owner(&receiver_expr));
                if let Some(class_symbol) = static_owner {
                    let mut arg_exprs = arg_exprs;
                    self.unify_dynamic_arguments(method_symbol, &mut arg_exprs);
                    let type_arguments = self.infer_call_type_arguments(method_symbol, &arg_exprs);
                    self.coerce_inferred_call_arguments(
                        method_symbol,
                        &type_arguments,
                        &mut arg_exprs,
                    );
                    TypedExpressionKind::StaticMethodCall {
                        class_symbol,
                        method_symbol,
                        arguments: arg_exprs,
                        type_arguments,
                    }
                } else if is_placeholder {
                    // Try to find a static extension method
                    if let Some((class_symbol, static_method_symbol)) =
                        self.find_static_extension_method(method_name, receiver_expr.expr_type)
                    {
                        let formal = self
                            .function_param_types_from_symbol(static_method_symbol)
                            .and_then(|params| params.first().copied());
                        let reflect_receiver = self
                            .context
                            .symbol_table
                            .get_symbol(class_symbol)
                            .is_some_and(|symbol| {
                                crate::tast::core::is_haxe_std_type(
                                    symbol,
                                    self.context.string_interner,
                                    &["Reflect"],
                                )
                            });
                        // An extension's receiver is its first declared argument.
                        let receiver_expr = self.coerce_arg_to_dynamic_param(
                            receiver_expr,
                            formal,
                            reflect_receiver,
                        );
                        let mut new_args = vec![receiver_expr];
                        new_args.extend(arg_exprs);
                        let var_type = self
                            .context
                            .symbol_table
                            .get_symbol(static_method_symbol)
                            .filter(|s| s.kind != crate::tast::symbols::SymbolKind::Function)
                            .map(|s| s.type_id);
                        if let Some(var_type) = var_type {
                            // A static var extension calls the var's function value.
                            let access = TypedExpressionKind::StaticFieldAccess {
                                class_symbol,
                                field_symbol: static_method_symbol,
                            };
                            let lifetime_id = self.assign_lifetime(&access, &var_type);
                            let metadata = self.analyze_expression_metadata(&access);
                            let function = TypedExpression {
                                expr_type: var_type,
                                kind: access,
                                usage: VariableUsage::Copy,
                                lifetime_id,
                                source_location: self.context.span_to_location(&expression.span),
                                metadata,
                            };
                            TypedExpressionKind::FunctionCall {
                                function: Box::new(function),
                                arguments: new_args,
                                type_arguments: Vec::new(),
                            }
                        } else {
                            let type_arguments = self.structural_call_type_arguments(
                                static_method_symbol,
                                &mut new_args,
                            );

                            TypedExpressionKind::StaticMethodCall {
                                class_symbol,
                                method_symbol: static_method_symbol,
                                arguments: new_args,
                                type_arguments,
                            }
                        }
                    } else {
                        // Every module is `using haxe.EnumValueTools`: a method an
                        // enum value lacks is that tool, the value its receiver.
                        // getIndex, getName and getParameters lower natively from
                        // the enum's own type, which the tool's EnumValue erases.
                        let enum_value = matches!(
                            self.context
                                .type_table
                                .borrow()
                                .get(receiver_expr.expr_type)
                                .map(|t| &t.kind),
                            Some(TypeKind::Enum { .. })
                        ) && !matches!(
                            self.context.string_interner.get(method_name),
                            Some("getIndex" | "getName" | "getParameters")
                        );
                        if enum_value {
                            let mk = |kind| Expr {
                                kind,
                                span: expression.span,
                            };
                            let mut tool_args = vec![(**obj_expr).clone()];
                            tool_args.extend(args.iter().cloned());
                            let call = mk(ExprKind::Call {
                                expr: Box::new(mk(ExprKind::Field {
                                    // A type of the module haxe.EnumTools.
                                    expr: Box::new(mk(ExprKind::Field {
                                        expr: Box::new(mk(ExprKind::Field {
                                            expr: Box::new(mk(ExprKind::Ident("haxe".to_string()))),
                                            field: "EnumTools".to_string(),
                                            is_optional: false,
                                        })),
                                        field: "EnumValueTools".to_string(),
                                        is_optional: false,
                                    })),
                                    field: field.clone(),
                                    is_optional: false,
                                })),
                                args: tool_args,
                            });
                            return self.lower_expression(&call);
                        }
                        if let Some(param) =
                            self.type_parameter_missing_member(receiver_expr.expr_type, method_name)
                        {
                            return Err(LoweringError::SemanticError {
                                message: format!(
                                    "{} has no field {}",
                                    param,
                                    self.context.string_interner.get(method_name).unwrap_or("")
                                ),
                                location: self.context.span_to_location(&expression.span),
                            });
                        }
                        // No static extension found, use regular method call
                        let mut arg_exprs = arg_exprs;
                        self.unify_dynamic_arguments(method_symbol, &mut arg_exprs);
                        let type_arguments = self.infer_method_type_arguments(
                            method_symbol,
                            &arg_exprs,
                            receiver_expr.expr_type,
                        );
                        self.coerce_inferred_call_arguments(
                            method_symbol,
                            &type_arguments,
                            &mut arg_exprs,
                        );
                        TypedExpressionKind::MethodCall {
                            receiver: Box::new(receiver_expr),
                            method_symbol,
                            arguments: arg_exprs,
                            type_arguments,
                            is_optional: is_optional_call,
                        }
                    }
                } else {
                    // Method was found on the receiver, use it
                    let mut arg_exprs = arg_exprs;
                    let signature =
                        self.context
                            .symbol_table
                            .get_symbol(method_symbol)
                            .map(|symbol| {
                                self.substitute_receiver_type(
                                    symbol.type_id,
                                    receiver_expr.expr_type,
                                )
                            });
                    let params = signature.and_then(|signature| {
                        let types = self.context.type_table.borrow();
                        match types.get(signature).map(|ty| &ty.kind) {
                            Some(TypeKind::Function { params, .. }) => Some(params.clone()),
                            _ => None,
                        }
                    });
                    if let Some(params) = params {
                        let mut bindings = BTreeMap::new();
                        for (formal, argument) in params.iter().zip(&arg_exprs) {
                            self.bind_type_params(*formal, argument.expr_type, &mut bindings);
                        }
                        let bindings: Vec<_> = bindings.into_iter().collect();
                        for (argument, formal) in arg_exprs.iter_mut().zip(params) {
                            let formal = self.substitute_type_bindings(formal, &bindings, false);
                            *argument =
                                self.coerce_arg_via_abstract_from(argument.clone(), Some(formal));
                        }
                    }
                    self.unify_dynamic_arguments(method_symbol, &mut arg_exprs);
                    let type_arguments = self.infer_method_type_arguments(
                        method_symbol,
                        &arg_exprs,
                        receiver_expr.expr_type,
                    );
                    self.coerce_inferred_call_arguments(
                        method_symbol,
                        &type_arguments,
                        &mut arg_exprs,
                    );
                    TypedExpressionKind::MethodCall {
                        receiver: Box::new(receiver_expr),
                        method_symbol,
                        arguments: arg_exprs,
                        type_arguments,
                        is_optional: is_optional_call,
                    }
                }
            }
            _ => {
                // A bare name a `import pkg.Type.*` brings in is the call
                // `pkg.Type.name(..)`: lowered as that, so it binds to the
                // owner's static and not to a same-named function elsewhere.
                if let ExprKind::Ident(name) = &expr.kind {
                    let interned = self.context.string_interner.intern(name);
                    if self.resolve_symbol_in_scope_hierarchy(interned).is_none() {
                        if let Some((owner, _)) = self.resolve_wildcard_static_owner(interned) {
                            // The owner's bare name when it resolves to the owner
                            // itself, else its qualified path (a package walk).
                            let owner_sym = self.context.symbol_table.get_symbol(owner);
                            let bare = owner_sym.and_then(|s| {
                                let bare = self.context.string_interner.get(s.name)?;
                                (self.resolve_symbol_in_scope_hierarchy(s.name) == Some(owner))
                                    .then(|| bare.to_owned())
                            });
                            let owner_path = bare.or_else(|| {
                                owner_sym
                                    .and_then(|s| {
                                        self.context
                                            .string_interner
                                            .get(s.qualified_name.unwrap_or(s.name))
                                    })
                                    .map(str::to_owned)
                            });
                            if let Some(owner_qn) = owner_path {
                                let mut parts = owner_qn.split('.');
                                let mut callee = Expr {
                                    kind: ExprKind::Ident(parts.next().unwrap_or("").to_string()),
                                    span: expr.span,
                                };
                                for part in parts.chain(std::iter::once(name.as_str())) {
                                    callee = Expr {
                                        kind: ExprKind::Field {
                                            expr: Box::new(callee),
                                            field: part.to_string(),
                                            is_optional: false,
                                        },
                                        span: expr.span,
                                    };
                                }
                                let synthetic = Expr {
                                    kind: ExprKind::Call {
                                        expr: Box::new(callee),
                                        args: args.to_vec(),
                                    },
                                    span: expression.span,
                                };
                                return self.lower_expression(&synthetic);
                            }
                        }
                    }
                }
                // Regular function call. A function literal called in place
                // takes its unannotated parameter types from the arguments.
                let mut callee_literal = expr;
                while let ExprKind::Paren(inner) = &callee_literal.kind {
                    callee_literal = inner;
                }
                let iife_hint = matches!(
                    callee_literal.kind,
                    ExprKind::Function(_) | ExprKind::Arrow { .. }
                )
                .then(|| arg_exprs.iter().map(|a| a.expr_type).collect::<Vec<_>>());
                self.lowering_callee = iife_hint.is_none();
                self.expected_lambda_params_stack.push(iife_hint);
                let func_expr = self.lower_expression(expr);
                self.expected_lambda_params_stack.pop();
                self.lowering_callee = false;
                let mut func_expr = func_expr?;

                // Check if this is an enum constructor call and instantiate its type
                if let TypedExpressionKind::Variable { symbol_id } = &func_expr.kind {
                    if let Some(symbol) = self.context.symbol_table.get_symbol(*symbol_id) {
                        let mut resolved_id = *symbol_id;
                        let mut is_variant =
                            symbol.kind == crate::tast::symbols::SymbolKind::EnumVariant;

                        // Name collision fix: if we resolved to a TYPE but this is a call
                        // with args (e.g., `Error("oops")`, `Bool(v != 0)`), search for an
                        // EnumVariant with the same name. A type called with args is only
                        // valid as an enum constructor, so a same-named variant must win.
                        // Covers `Result.Error` vs the `haxe.io.Error` enum type AND
                        // `MetaValue.Bool` vs the builtin `Bool` Abstract type (the variant
                        // is shadowed in scope by the primitive; without this the
                        // construction silently elides to a value-less return -> W0020 ->
                        // SIGILL). Selection prefers an imported parent enum; falls back to
                        // a single unambiguous candidate for same-file (unimported) enums.
                        if !is_variant
                            && matches!(
                                symbol.kind,
                                crate::tast::symbols::SymbolKind::Enum
                                    | crate::tast::symbols::SymbolKind::Abstract
                                    | crate::tast::symbols::SymbolKind::Class
                                    | crate::tast::symbols::SymbolKind::Interface
                                    | crate::tast::symbols::SymbolKind::TypeAlias
                            )
                            && !arg_exprs.is_empty()
                        {
                            let name = symbol.name;
                            // Match by NAME STRING, not InternedString id: the colliding
                            // type symbol (e.g. builtin `Bool`) and the enum variant
                            // (`MetaValue.Bool`) are interned in different contexts and get
                            // different ids, so an id-only compare finds zero candidates.
                            let name_str = self
                                .context
                                .string_interner
                                .get(name)
                                .map(|s| s.to_string());
                            // Collect all enum variants (id, name) owned, releasing the
                            // symbol_table borrow before re-borrowing the interner.
                            let all_variants: Vec<_> = self
                                .context
                                .symbol_table
                                .all_symbols()
                                .filter(|s| s.kind == crate::tast::symbols::SymbolKind::EnumVariant)
                                .map(|s| (s.id, s.name))
                                .collect();
                            let candidates: Vec<_> = all_variants
                                .into_iter()
                                .filter(|(_, vn)| {
                                    *vn == name
                                        || (name_str.is_some()
                                            && self
                                                .context
                                                .string_interner
                                                .get(*vn)
                                                .map(|s| s.to_string())
                                                == name_str)
                                })
                                .map(|(id, _)| id)
                                .collect();

                            // Build set of imported qualified names from user imports
                            let mut imported_qnames = std::collections::BTreeSet::new();
                            for scope_id in [self.context.current_scope, ScopeId::first()] {
                                for entry in self.context.import_resolver.get_imports(scope_id) {
                                    let qn: String = entry
                                        .package_path
                                        .package
                                        .iter()
                                        .filter_map(|s| self.context.string_interner.get(*s))
                                        .chain(std::iter::once(
                                            self.context
                                                .string_interner
                                                .get(entry.package_path.name)
                                                .unwrap_or(""),
                                        ))
                                        .collect::<Vec<_>>()
                                        .join(".");
                                    imported_qnames.insert(qn);
                                }
                            }

                            // Pick the candidate whose parent enum's qualified name is imported
                            for &candidate_id in &candidates {
                                if let Some(parent_enum) = self
                                    .context
                                    .symbol_table
                                    .find_parent_enum_for_constructor(candidate_id)
                                {
                                    if let Some(parent_sym) =
                                        self.context.symbol_table.get_symbol(parent_enum)
                                    {
                                        if let Some(qn) = parent_sym.qualified_name {
                                            let qn_str =
                                                self.context.string_interner.get(qn).unwrap_or("");
                                            if imported_qnames.contains(qn_str) {
                                                if let Some(variant_sym) = self
                                                    .context
                                                    .symbol_table
                                                    .get_symbol(candidate_id)
                                                {
                                                    resolved_id = candidate_id;
                                                    is_variant = true;
                                                    func_expr = TypedExpression {
                                                        kind: TypedExpressionKind::Variable {
                                                            symbol_id: resolved_id,
                                                        },
                                                        expr_type: variant_sym.type_id,
                                                        usage: func_expr.usage.clone(),
                                                        lifetime_id: func_expr.lifetime_id,
                                                        source_location: func_expr.source_location,
                                                        metadata: func_expr.metadata.clone(),
                                                    };
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Same-file / unimported enum: the import-based match above
                            // didn't fire (the parent enum is declared in the same file as
                            // its consumer, so it is never in `imported_qnames`). Dedupe the
                            // candidates by their parent enum's qualified name — import
                            // compilation registers the same variant in multiple contexts,
                            // so raw `candidates.len()` is often >1 for one logical variant.
                            // If all candidates share ONE parent enum, the variant is
                            // unambiguous — prefer it. This is the `MetaValue.Bool` case.
                            if !is_variant && !candidates.is_empty() {
                                let mut parent_qns = std::collections::BTreeSet::new();
                                for &c in &candidates {
                                    if let Some(pe) = self
                                        .context
                                        .symbol_table
                                        .find_parent_enum_for_constructor(c)
                                    {
                                        if let Some(ps) = self.context.symbol_table.get_symbol(pe) {
                                            // Key by qualified name when set, else the
                                            // bare enum name — a same-file enum's parent
                                            // often has no qualified_name, and multiple
                                            // registrations would otherwise look distinct.
                                            let key = ps
                                                .qualified_name
                                                .or(Some(ps.name))
                                                .and_then(|q| self.context.string_interner.get(q))
                                                .map(|s| s.to_string())
                                                .unwrap_or_else(|| format!("#{:?}", pe));
                                            parent_qns.insert(key);
                                        }
                                    }
                                }
                                if parent_qns.len() == 1 {
                                    let candidate_id = candidates[0];
                                    if let Some(variant_sym) =
                                        self.context.symbol_table.get_symbol(candidate_id)
                                    {
                                        resolved_id = candidate_id;
                                        is_variant = true;
                                        func_expr = TypedExpression {
                                            kind: TypedExpressionKind::Variable {
                                                symbol_id: resolved_id,
                                            },
                                            expr_type: variant_sym.type_id,
                                            usage: func_expr.usage.clone(),
                                            lifetime_id: func_expr.lifetime_id,
                                            source_location: func_expr.source_location,
                                            metadata: func_expr.metadata.clone(),
                                        };
                                    }
                                }
                            }
                        }

                        if is_variant {
                            // This is an enum constructor - instantiate its function type
                            func_expr = self.instantiate_enum_constructor_type(
                                resolved_id,
                                &arg_exprs,
                                func_expr,
                            )?;
                        }
                    }
                }

                // Check if this is an unqualified call to a method on the current class.
                // In Haxe, `calculate(10, 20)` inside a class method is `this.calculate(10, 20)`,
                // and `staticMethod()` is `ClassName.staticMethod()`.
                if let TypedExpressionKind::Variable { symbol_id } = &func_expr.kind {
                    let method_info =
                        self.context
                            .class_context_stack
                            .last()
                            .and_then(|class_sym| {
                                self.class_methods.get(class_sym).and_then(|methods| {
                                    methods
                                        .iter()
                                        .find(|(_, sym, _)| *sym == *symbol_id)
                                        .map(|(_, _, is_static)| (*class_sym, *is_static))
                                })
                            });

                    if let Some((class_symbol, is_static)) = method_info {
                        let method_symbol = *symbol_id;
                        // Get the return type of the method
                        let return_type = {
                            let sym = self.context.symbol_table.get_symbol(method_symbol);
                            if let Some(sym) = sym {
                                let type_table = self.context.type_table.borrow();
                                if let Some(method_type) = type_table.get(sym.type_id) {
                                    match &method_type.kind {
                                        crate::tast::core::TypeKind::Function {
                                            params,
                                            return_type,
                                            ..
                                        } => {
                                            let ret = *return_type;
                                            // If return type is a TypeParameter, infer from arguments
                                            if type_table.is_type_parameter(ret) {
                                                let mut inferred = ret;
                                                for (i, param_ty) in params.iter().enumerate() {
                                                    if *param_ty == ret && i < arg_exprs.len() {
                                                        inferred = arg_exprs[i].expr_type;
                                                        break;
                                                    }
                                                }
                                                inferred
                                            } else {
                                                ret
                                            }
                                        }
                                        _ => sym.type_id,
                                    }
                                } else {
                                    sym.type_id
                                }
                            } else {
                                func_expr.expr_type
                            }
                        };

                        let kind = if is_static {
                            // Static methods: create StaticMethodCall with the class symbol
                            let type_arguments =
                                self.structural_call_type_arguments(method_symbol, &mut arg_exprs);
                            TypedExpressionKind::StaticMethodCall {
                                class_symbol,
                                method_symbol,
                                arguments: arg_exprs,
                                type_arguments,
                            }
                        } else {
                            // Instance methods: create MethodCall with implicit `this` receiver
                            let this_name = self.context.intern_string("this");
                            let this_symbol = self
                                .resolve_symbol_in_scope_hierarchy(this_name)
                                .unwrap_or_else(|| {
                                    self.context.symbol_table.create_variable(this_name)
                                });
                            let this_type = self
                                .context
                                .class_context_stack
                                .last()
                                .and_then(|cs| self.context.symbol_table.get_symbol(*cs))
                                .map(|s| s.type_id)
                                .unwrap_or_else(|| self.context.type_table.borrow().dynamic_type());
                            let receiver = TypedExpression {
                                expr_type: this_type,
                                kind: TypedExpressionKind::Variable {
                                    symbol_id: this_symbol,
                                },
                                usage: VariableUsage::Copy,
                                lifetime_id: crate::tast::LifetimeId::first(),
                                source_location: self.context.create_location(),
                                metadata: ExpressionMetadata::default(),
                            };
                            let mut arg_exprs = arg_exprs;
                            self.unify_dynamic_arguments(method_symbol, &mut arg_exprs);
                            let type_arguments =
                                self.infer_call_type_arguments(method_symbol, &arg_exprs);
                            self.coerce_inferred_call_arguments(
                                method_symbol,
                                &type_arguments,
                                &mut arg_exprs,
                            );
                            TypedExpressionKind::MethodCall {
                                receiver: Box::new(receiver),
                                method_symbol,
                                arguments: arg_exprs,
                                type_arguments,
                                is_optional: false,
                            }
                        };

                        // Type parameters the return mentions bind from the
                        // arguments, through function types too.
                        let return_type = match &kind {
                            TypedExpressionKind::StaticMethodCall { arguments, .. }
                            | TypedExpressionKind::MethodCall { arguments, .. } => {
                                self.bind_return_type_params(return_type, method_symbol, arguments)
                            }
                            _ => return_type,
                        };
                        let return_type = match &kind {
                            TypedExpressionKind::StaticMethodCall { type_arguments, .. } => self
                                .return_type_with_type_args(
                                    method_symbol,
                                    type_arguments,
                                    return_type,
                                ),
                            // A parameter only the result names is bound by the context.
                            TypedExpressionKind::MethodCall { type_arguments, .. }
                                if self.mentions_type_param(return_type) =>
                            {
                                self.return_type_with_type_args(
                                    method_symbol,
                                    type_arguments,
                                    return_type,
                                )
                            }
                            _ => return_type,
                        };
                        let usage = VariableUsage::Copy;
                        let lifetime_id = self.assign_lifetime(&kind, &return_type);
                        let metadata = self.analyze_expression_metadata(&kind);
                        return Ok(TypedExpression {
                            expr_type: return_type,
                            kind,
                            usage,
                            lifetime_id,
                            source_location: self.context.create_location(),
                            metadata,
                        });
                    }
                }

                // A bare call to an inherited method lands here, as a
                // FunctionCall over the callee symbol rather than a MethodCall.
                let mut arg_exprs = arg_exprs;
                let callee_symbol = match &func_expr.kind {
                    TypedExpressionKind::Variable { symbol_id } => Some(*symbol_id),
                    TypedExpressionKind::FieldAccess { field_symbol, .. }
                    | TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => {
                        Some(*field_symbol)
                    }
                    _ => None,
                };
                if let Some(callee) = callee_symbol {
                    self.unify_dynamic_arguments(callee, &mut arg_exprs);
                }
                let type_arguments = match &func_expr.kind {
                    TypedExpressionKind::Variable { symbol_id } => {
                        self.infer_call_type_arguments(*symbol_id, &arg_exprs)
                    }
                    TypedExpressionKind::FieldAccess {
                        object,
                        field_symbol,
                        ..
                    } => self.infer_method_type_arguments(
                        *field_symbol,
                        &arg_exprs,
                        object.expr_type,
                    ),
                    TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => {
                        self.infer_call_type_arguments(*field_symbol, &arg_exprs)
                    }
                    _ => Vec::new(),
                };
                if let Some(callee) = callee_symbol {
                    self.coerce_inferred_call_arguments(callee, &type_arguments, &mut arg_exprs);
                }
                TypedExpressionKind::FunctionCall {
                    function: Box::new(func_expr),
                    arguments: arg_exprs,
                    type_arguments,
                }
            }
        };

        // Build the TypedExpression for the non-early-return paths
        let expr_type = self.infer_expression_type(&kind)?;
        let expr_type = match &kind {
            TypedExpressionKind::StaticMethodCall {
                method_symbol,
                type_arguments,
                ..
            } => self.return_type_with_type_args(*method_symbol, type_arguments, expr_type),
            // A parameter only the result names is bound by the context.
            TypedExpressionKind::MethodCall {
                method_symbol,
                type_arguments,
                ..
            } if self.mentions_type_param(expr_type) => {
                self.return_type_with_type_args(*method_symbol, type_arguments, expr_type)
            }
            // A local generic function: its result names the literal's own T.
            TypedExpressionKind::FunctionCall {
                function,
                type_arguments,
                ..
            } => match &function.kind {
                TypedExpressionKind::Variable { symbol_id } => {
                    self.return_type_with_type_args(*symbol_id, type_arguments, expr_type)
                }
                _ => expr_type,
            },
            _ => expr_type,
        };
        let usage = self.determine_variable_usage(&kind);
        let lifetime_id = self.assign_lifetime(&kind, &expr_type);
        let metadata = self.analyze_expression_metadata(&kind);

        Ok(TypedExpression {
            expr_type,
            kind,
            usage,
            lifetime_id,
            source_location: self.context.span_to_location(&expression.span),
            metadata,
        })
    }

    /// A reference to a generic function (`Reflect.compare`, typed `(T, T) -> Int`)
    /// passed where a concrete function type of the same arity is expected takes
    /// that type, as a lambda in the same position is typed from its hint.
    fn instantiate_function_reference(
        &self,
        mut typed: TypedExpression,
        hint: Option<TypeId>,
    ) -> TypedExpression {
        use crate::tast::core::TypeKind;
        let Some(hint) = hint else { return typed };
        if matches!(typed.kind, TypedExpressionKind::FunctionLiteral { .. }) {
            return typed;
        }
        let tt = self.context.type_table.borrow();
        let is_param = |t: TypeId| {
            matches!(
                tt.get(t).map(|i| &i.kind),
                Some(TypeKind::TypeParameter { .. })
            )
        };
        let generic = match tt.get(typed.expr_type).map(|i| &i.kind) {
            Some(TypeKind::Function { params, .. }) => {
                Some(params.clone()).filter(|p| p.iter().any(|t| is_param(*t)))
            }
            _ => None,
        };
        let concrete = match tt.get(hint).map(|i| &i.kind) {
            Some(TypeKind::Function { params, .. }) => {
                Some(params.clone()).filter(|p| !p.iter().any(|t| is_param(*t)))
            }
            _ => None,
        };
        if let (Some(g), Some(c)) = (generic, concrete) {
            if g.len() == c.len() {
                typed.expr_type = hint;
            }
        }
        typed
    }

    /// Infer the return type of a method call, substituting type parameters from the receiver.
    pub(crate) fn structural_method_return_type(
        &self,
        receiver_type: TypeId,
        method: crate::tast::InternedString,
    ) -> Option<TypeId> {
        let trace = std::env::var_os("RAYZOR_STRUCT_TRACE").is_some();
        let mname = self
            .context
            .string_interner
            .get(method)
            .unwrap_or("?")
            .to_string();
        let mut current = receiver_type;
        // What each instantiated alias on the way binds its declaration's
        // parameters to; the structure itself mentions only the parameters.
        let mut bindings: Vec<(SymbolId, TypeId)> = Vec::new();
        for step in 0..8 {
            let kind = {
                let tt = self.context.type_table.borrow();
                tt.get(current).map(|ti| ti.kind.clone())
            };
            if trace {
                eprintln!(
                    "[STRUCT] m={mname} step={step} ty={current:?} kind={:?}",
                    kind.as_ref().map(std::mem::discriminant)
                );
            }
            let kind = kind?;
            match kind {
                crate::tast::core::TypeKind::Anonymous { fields } => {
                    let field = fields.iter().find(|f| f.name == method)?;
                    let r = {
                        let tt = self.context.type_table.borrow();
                        match tt.get(field.type_id).map(|i| &i.kind) {
                            Some(crate::tast::core::TypeKind::Function { return_type, .. }) => {
                                Some(*return_type)
                            }
                            _ => None,
                        }
                    };
                    if trace {
                        eprintln!("[STRUCT]   -> {r:?}");
                    }
                    return r.map(|t| self.substitute_alias_args(t, &bindings));
                }
                crate::tast::core::TypeKind::TypeAlias {
                    symbol_id,
                    target_type,
                    type_args,
                } => {
                    bindings.extend(self.alias_bindings(symbol_id, &type_args));
                    current = target_type
                }
                crate::tast::core::TypeKind::GenericInstance { base_type, .. } => {
                    current = base_type
                }
                // `Null<S>.m()`, as `?.` reaches it, typed for a macro's probe
                // only: the runtime chain guards each `?.` link alone, so a
                // typed `[i]` after the call would index its null.
                crate::tast::core::TypeKind::Optional { inner_type, .. }
                    if self.macro_probe_depth > 0 =>
                {
                    current = inner_type
                }
                // A typedef pre-registered as a class keeps that symbol kind, so
                // its instantiation is a Class node whose arguments bind the
                // alias's parameters all the same.
                crate::tast::core::TypeKind::Class {
                    symbol_id,
                    type_args,
                } => {
                    bindings.extend(self.alias_bindings(symbol_id, &type_args));
                    let resolved = {
                        self.context
                            .type_table
                            .borrow()
                            .resolve_type_alias(symbol_id)
                    };
                    if trace {
                        eprintln!("[STRUCT]   class -> alias {resolved:?}");
                    }
                    if resolved == current {
                        return None;
                    }
                    current = resolved;
                }
                _ => {
                    if trace {
                        eprintln!("[STRUCT]   stop");
                    }
                    return None;
                }
            }
        }
        None
    }

    /// What an instantiated alias binds each parameter of its declaration to.
    pub(crate) fn alias_bindings(
        &self,
        alias: SymbolId,
        args: &[TypeId],
    ) -> Vec<(SymbolId, TypeId)> {
        let tt = self.context.type_table.borrow();
        // The declaration: the symbol's own type, or -- for a typedef
        // pre-registered as a class, whose symbol carries the class type --
        // the alias node registered under the symbol.
        let decl_params = self
            .context
            .symbol_table
            .get_symbol(alias)
            .and_then(|s| tt.get(s.type_id))
            .and_then(|decl| match &decl.kind {
                crate::tast::core::TypeKind::TypeAlias { type_args, .. } => Some(type_args.clone()),
                _ => None,
            })
            .or_else(|| {
                tt.types_for_symbol(alias)?
                    .iter()
                    .find_map(|t| match &tt.get(*t)?.kind {
                        crate::tast::core::TypeKind::TypeAlias { type_args, .. }
                            if type_args.iter().any(|p| {
                                matches!(
                                    tt.get(*p).map(|i| &i.kind),
                                    Some(crate::tast::core::TypeKind::TypeParameter { .. })
                                )
                            }) =>
                        {
                            Some(type_args.clone())
                        }
                        _ => None,
                    })
            });
        let Some(params) = decl_params else {
            return Vec::new();
        };
        params
            .iter()
            .zip(args)
            .filter_map(|(p, a)| match tt.get(*p).map(|i| &i.kind) {
                Some(crate::tast::core::TypeKind::TypeParameter { symbol_id, .. }) if p != a => {
                    Some((*symbol_id, *a))
                }
                _ => None,
            })
            .collect()
    }

    /// `ty` with every bound parameter replaced; a node is rebuilt only where
    /// something under it changed.
    pub(crate) fn substitute_alias_args(
        &self,
        ty: TypeId,
        bindings: &[(SymbolId, TypeId)],
    ) -> TypeId {
        self.substitute_type_bindings(ty, bindings, true)
    }

    /// Class arguments substitute simultaneously: `C<Array<T>>` must retain the
    /// caller's T inside Array instead of expanding it through the same binding.
    pub(crate) fn substitute_type_bindings(
        &self,
        ty: TypeId,
        bindings: &[(SymbolId, TypeId)],
        expand_bindings: bool,
    ) -> TypeId {
        crate::tast::type_substitution::TypeSubstitutions {
            type_table: self.context.type_table,
            symbol_table: self.context.symbol_table,
            class_type_params: Some(&self.class_type_params),
        }
        .substitute_type_bindings(ty, bindings, expand_bindings)
    }

    /// Whether the expression being lowered is expected to be an object: its
    /// slot (an assignment target, a declared variable, an argument, a return)
    /// is typed Dynamic or as an anonymous structure.
    pub(crate) fn expects_object_value(&self) -> bool {
        use crate::tast::core::TypeKind;
        let expected = self
            .expected_arg_type_stack
            .last()
            .copied()
            .flatten()
            .or(self.context.expected_new_type_hint);
        let Some(ty) = expected else {
            return false;
        };
        let tt = self.context.type_table.borrow();
        let mut cur = ty;
        for _ in 0..4 {
            match tt.get(cur).map(|t| &t.kind) {
                Some(TypeKind::Dynamic) | Some(TypeKind::Anonymous { .. }) => return true,
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = *target_type,
                Some(TypeKind::Optional { inner_type }) => cur = *inner_type,
                _ => return false,
            }
        }
        false
    }

    /// Resolve an un-parameterised generic local from its first use, the way
    /// Haxe resolves a monomorph: `var l = new List(); l.add(x)` makes `l` a
    /// `List<typeof x>`. Until then the local carries the class's own formal T
    /// as its argument, and everything downstream that needs T -- unboxing an
    /// erased `first()`, most visibly -- has nothing to resolve.
    ///
    /// Only a variable receiver, only a class declaring exactly one type
    /// parameter, and only when the call binds it to one concrete type.
    pub(crate) fn refine_generic_receiver_from_call(
        &mut self,
        receiver: &TypedExpression,
        method_symbol: SymbolId,
        arguments: &[TypedExpression],
    ) {
        use crate::tast::core::TypeKind;
        let TypedExpressionKind::Variable { symbol_id: var } = &receiver.kind else {
            return;
        };
        // The outermost symbol names the type the user wrote (the `List`
        // alias); the instantiated type is created against it so it lands on
        // the same TypeId an annotation would.
        let (outer_sym, class_sym) = {
            let tt = self.context.type_table.borrow();
            // "Un-instantiated" is not "no arguments": `new List()` carries
            // the class's own formal T as its argument until something binds
            // it. Either shape counts.
            let unbound = |args: &[TypeId]| {
                args.is_empty()
                    || args.iter().all(|a| {
                        matches!(
                            tt.get(*a).map(|t| &t.kind),
                            Some(TypeKind::TypeParameter { .. }) | Some(TypeKind::Unknown)
                        )
                    })
            };
            let (outer, mut cur) = match tt.get(receiver.expr_type).map(|t| &t.kind) {
                Some(TypeKind::Class {
                    symbol_id,
                    type_args,
                    ..
                })
                | Some(TypeKind::TypeAlias {
                    symbol_id,
                    type_args,
                    ..
                }) if unbound(type_args) => (*symbol_id, receiver.expr_type),
                _ => return,
            };
            let mut class = None;
            for _ in 0..8 {
                match tt.get(cur).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => cur = *target_type,
                    Some(TypeKind::Class { symbol_id, .. }) => {
                        class = Some(*symbol_id);
                        break;
                    }
                    _ => break,
                }
            }
            let Some(class) = class else { return };
            (outer, class)
        };
        let declared_count = self
            .class_type_params
            .get(&class_sym)
            .map(|ps| ps.len())
            .or_else(|| {
                self.context
                    .symbol_table
                    .get_class_type_params(class_sym)
                    .map(|ps| ps.len())
            });
        let bound = {
            let Some(fn_ty) = self
                .context
                .symbol_table
                .get_symbol(method_symbol)
                .map(|s| s.type_id)
                .filter(|t| t.is_valid())
            else {
                return;
            };
            let tt = self.context.type_table.borrow();
            let Some(TypeKind::Function { params, .. }) = tt.get(fn_ty).map(|i| &i.kind) else {
                return;
            };
            let mut bound: Option<TypeId> = None;
            for (declared, arg) in params.iter().zip(arguments.iter()) {
                let is_param = matches!(
                    tt.get(*declared).map(|i| &i.kind),
                    Some(TypeKind::TypeParameter { .. })
                );
                if !is_param {
                    continue;
                }
                // The class must declare exactly one parameter, and this
                // formal must be it. A class reached through its package
                // path may carry no parameter list of its own; the formal
                // still names the declaration's.
                let declares_one = declared_count
                    .or_else(|| self.context.symbol_table.declared_param_count_of(*declared))
                    == Some(1);
                if !declares_one {
                    return;
                }
                let informative = !matches!(
                    tt.get(arg.expr_type).map(|i| &i.kind),
                    Some(TypeKind::TypeParameter { .. })
                        | Some(TypeKind::Dynamic)
                        | Some(TypeKind::Unknown)
                        | Some(TypeKind::Error)
                        | None
                );
                if !informative {
                    continue;
                }
                match bound {
                    None => bound = Some(arg.expr_type),
                    Some(b) if b == arg.expr_type => {}
                    Some(_) => return,
                }
            }
            match bound {
                Some(b) => b,
                None => return,
            }
        };
        let refined = self
            .context
            .type_table
            .borrow_mut()
            .create_class_type(outer_sym, vec![bound]);
        self.context.symbol_table.update_symbol_type(*var, refined);
    }

    /// A field typed with a typedef of Array that was registered as a class
    /// (its use typed before its declaration) reads as that Array, keeping
    /// any `Null<>` around it.
    pub(crate) fn registered_alias_as_array(&self, ty: TypeId) -> TypeId {
        use crate::tast::core::TypeKind;
        let (inner, optional) = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => (*inner_type, true),
            _ => (ty, false),
        };
        let is_class = matches!(
            self.context.type_table.borrow().get(inner).map(|t| &t.kind),
            Some(TypeKind::Class { type_args, .. }) if type_args.is_empty()
        );
        if !is_class {
            return ty;
        }
        let array = self.late_array_alias(inner);
        if array == inner {
            return ty;
        }
        if optional {
            self.context
                .type_table
                .borrow_mut()
                .create_optional_type(array)
        } else {
            array
        }
    }

    /// A method receiver typed as a typedef of Array, possibly `Null<>`, is
    /// the Array itself: its methods and element type are Array's. A typedef
    /// whose use was typed before its declaration was registered as a class,
    /// and is found through the alias type declared for its symbol.
    fn late_array_alias(&self, ty: TypeId) -> TypeId {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let is_array =
            |t: TypeId| matches!(tt.get(t).map(|x| &x.kind), Some(TypeKind::Array { .. }));
        let mut current = ty;
        for _ in 0..4 {
            current = match tt.get(current).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => *inner_type,
                Some(TypeKind::TypeAlias { target_type, .. }) => *target_type,
                Some(TypeKind::Class {
                    symbol_id,
                    type_args,
                }) if type_args.is_empty() => {
                    let Some(target) = tt.types_for_symbol(*symbol_id).and_then(|ts| {
                        ts.iter().find_map(|t| match tt.get(*t).map(|ti| &ti.kind) {
                            Some(TypeKind::TypeAlias { target_type, .. }) => Some(*target_type),
                            _ => None,
                        })
                    }) else {
                        return ty;
                    };
                    target
                }
                _ => break,
            };
            if is_array(current) {
                return current;
            }
        }
        ty
    }

    /// A Dynamic argument for a formal that is a bare type variable, which
    /// another argument binds to String, is read as a String: Haxe unifies
    /// the Dynamic with it, and the specialized callee reads the slot as one.
    /// Only String: its conversion tells a box from a raw value by tag, where
    /// any other target would unbox values that decayed to Dynamic raw.
    pub(crate) fn unify_dynamic_arguments(
        &self,
        callee_symbol: SymbolId,
        arguments: &mut [TypedExpression],
    ) {
        use crate::tast::core::TypeKind;
        let Some(fn_type) = self
            .context
            .symbol_table
            .get_symbol(callee_symbol)
            .map(|s| s.type_id)
            .filter(|t| t.is_valid())
        else {
            return;
        };
        let tt = self.context.type_table.borrow();
        let Some(TypeKind::Function { params, .. }) = tt.get(fn_type).map(|i| &i.kind) else {
            return;
        };
        let var_of = |ty: TypeId| match tt.get(ty).map(|t| &t.kind) {
            Some(TypeKind::TypeParameter { symbol_id, .. }) => Some(*symbol_id),
            _ => None,
        };
        let is_dynamic =
            |ty: TypeId| matches!(tt.get(ty).map(|t| &t.kind), Some(TypeKind::Dynamic));
        let is_string = |ty: TypeId| matches!(tt.get(ty).map(|t| &t.kind), Some(TypeKind::String));
        let mut bound: BTreeMap<SymbolId, Option<TypeId>> = BTreeMap::new();
        for (declared, argument) in params.iter().zip(arguments.iter()) {
            if let Some(var) = var_of(*declared) {
                if is_string(argument.expr_type) {
                    let entry = bound.entry(var).or_insert(Some(argument.expr_type));
                    if *entry != Some(argument.expr_type) {
                        *entry = None;
                    }
                }
            }
        }
        let targets: Vec<(usize, TypeId)> = params
            .iter()
            .zip(arguments.iter())
            .enumerate()
            .filter_map(|(i, (declared, argument))| {
                let ty = (*bound.get(&var_of(*declared)?)?)?;
                is_dynamic(argument.expr_type).then_some((i, ty))
            })
            .collect();
        drop(tt);
        for (i, target_type) in targets {
            let argument = arguments[i].clone();
            arguments[i] = TypedExpression {
                expr_type: target_type,
                usage: argument.usage.clone(),
                lifetime_id: argument.lifetime_id,
                source_location: argument.source_location,
                metadata: argument.metadata.clone(),
                kind: TypedExpressionKind::Cast {
                    expression: Box::new(argument),
                    target_type,
                    cast_kind: CastKind::Unsafe,
                },
            };
        }
    }

    pub(crate) fn type_declares_interface(&self, class: SymbolId, interface: SymbolId) -> bool {
        if self
            .context
            .symbol_table
            .implements_interface(class, interface)
        {
            return true;
        }
        let Some(index) = &self.static_sig_index else {
            return false;
        };
        let name = |id| {
            let symbol = self.context.symbol_table.get_symbol(id)?;
            self.context
                .string_interner
                .get(symbol.qualified_name.unwrap_or(symbol.name))
                .map(str::to_owned)
        };
        let (Some(class), Some(interface)) = (name(class), name(interface)) else {
            return false;
        };
        let mut queue = std::collections::VecDeque::from([class]);
        let mut seen = std::collections::BTreeSet::new();
        let mut index = index.borrow_mut();
        while let Some(name) = queue.pop_front() {
            if name == interface {
                return true;
            }
            if !seen.insert(name.clone()) {
                continue;
            }
            queue.extend(index.interfaces_of(&name));
            queue.extend(index.parent_of(&name));
        }
        false
    }

    /// Type arguments for a call to a generic method, recovered by matching the
    /// declared parameter types against the actual argument types.
    ///
    /// The typer is the only place this is knowable. `Array<T>` lowers to an
    /// opaque pointer in MIR, so by then the callee's signature AND the
    /// argument registers are both `*void` and nothing says what T was. With
    /// no type arguments the monomorphizer skips specialization, the backend
    /// trap-stubs the generic template, and that stub cascades to every caller.
    ///
    /// One type parameter only: `TypeKind::Function` does not record the order
    /// in which a callee declares its type parameters, and MIR consumes these
    /// positionally, so with two variables nothing here says which is which.
    pub(crate) fn infer_call_type_arguments(
        &self,
        callee_symbol: SymbolId,
        arguments: &[TypedExpression],
    ) -> Vec<TypeId> {
        self.infer_call_type_arguments_with_result(
            callee_symbol,
            arguments,
            self.call_result_hint,
            Vec::new(),
            false,
        )
    }

    /// As `infer_call_type_arguments`, for a method called on `receiver`:
    /// the receiver's type arguments fix the class's own parameters.
    pub(crate) fn infer_method_type_arguments(
        &self,
        callee_symbol: SymbolId,
        arguments: &[TypedExpression],
        receiver: TypeId,
    ) -> Vec<TypeId> {
        let fixed = self.receiver_class_bindings(receiver);
        self.infer_call_type_arguments_with_result(
            callee_symbol,
            arguments,
            self.call_result_hint,
            fixed,
            false,
        )
    }

    /// The parameters a conversion's `result` names, bound to the expected
    /// abstract's arguments at the same positions, Dynamic included, which
    /// unification skips.
    fn result_bindings_from_expected(
        &self,
        result: TypeId,
        expected: TypeId,
    ) -> Vec<(SymbolId, TypeId)> {
        use crate::tast::core::TypeKind;
        let table = self.context.type_table.borrow();
        let args_of = |ty: TypeId| match table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Abstract {
                symbol_id,
                type_args,
                ..
            }) => Some((*symbol_id, type_args.clone())),
            _ => None,
        };
        match (args_of(result), args_of(expected)) {
            (Some((r, rs)), Some((f, fs))) if r == f && rs.len() == fs.len() => rs
                .iter()
                .zip(&fs)
                .filter_map(|(r, f)| match table.get(*r).map(|t| &t.kind) {
                    Some(TypeKind::TypeParameter { symbol_id, .. }) => Some((*symbol_id, *f)),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The class parameters `receiver`'s type arguments bind.
    fn receiver_class_bindings(&self, receiver: TypeId) -> Vec<(SymbolId, TypeId)> {
        use crate::tast::core::TypeKind;
        let table = self.context.type_table.borrow();
        let mut ty = receiver;
        for _ in 0..16 {
            ty = Self::resolve_alias_chain(&table, ty);
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                Some(TypeKind::Class {
                    symbol_id,
                    type_args,
                }) => {
                    let Some(params) = self.context.symbol_table.get_class_type_params(*symbol_id)
                    else {
                        return Vec::new();
                    };
                    if params.len() != type_args.len() {
                        return Vec::new();
                    }
                    return params
                        .iter()
                        .zip(type_args)
                        .filter_map(|(param, arg)| match table.get(*param).map(|t| &t.kind) {
                            Some(TypeKind::TypeParameter { symbol_id, .. }) => {
                                Some((*symbol_id, *arg))
                            }
                            _ => None,
                        })
                        .collect();
                }
                _ => return Vec::new(),
            }
        }
        Vec::new()
    }

    /// With `rebind_nullable`, a variable an argument binds to `Null<X>` takes
    /// the `X` the expected result names; a context that only names a
    /// parameter the arguments leave open does not rebind one they bound.
    fn infer_call_type_arguments_with_result(
        &self,
        callee_symbol: SymbolId,
        arguments: &[TypedExpression],
        expected_result: Option<TypeId>,
        fixed: Vec<(SymbolId, TypeId)>,
        rebind_nullable: bool,
    ) -> Vec<TypeId> {
        use crate::tast::core::TypeKind;
        let is_fixed = |var: &SymbolId| fixed.iter().any(|(bound, _)| bound == var);

        let Some(fn_type) = self
            .context
            .symbol_table
            .get_symbol(callee_symbol)
            .map(|s| s.type_id)
            .filter(|t| t.is_valid())
        else {
            return Vec::new();
        };
        let table = self.context.type_table.borrow();
        let Some(TypeKind::Function {
            params,
            return_type,
            ..
        }) = table.get(fn_type).map(|i| i.kind.clone())
        else {
            return Vec::new();
        };

        let result_depends_on_parameters = self.type_mentions_type_param(&table, return_type);
        drop(table);
        // Values bind first; a function literal's own types were read off
        // these same formals, so it only fills what the values left open.
        let is_function = |slf: &Self, ty: TypeId| {
            matches!(
                slf.context.type_table.borrow().get(ty).map(|t| &t.kind),
                Some(TypeKind::Function { .. })
            )
        };
        let mut bindings: Vec<(SymbolId, TypeId)> = Vec::new();
        for (declared, argument) in params.iter().zip(arguments.iter()) {
            if !is_function(self, argument.expr_type) {
                let declared = self
                    .class_literal_parameter(*declared, argument)
                    .unwrap_or(*declared);
                self.unify_call_type_args(declared, argument.expr_type, &mut bindings);
            }
        }
        for (declared, argument) in params.iter().zip(arguments.iter()) {
            if is_function(self, argument.expr_type) {
                let mut from_function = Vec::new();
                self.unify_call_type_args(*declared, argument.expr_type, &mut from_function);
                for (var, ty) in from_function {
                    if !bindings.iter().any(|(v, _)| *v == var) {
                        bindings.push((var, ty));
                    }
                }
            }
        }
        // The expected result fills variables absent from the source arguments.
        if let Some(expected) = expected_result {
            let mut from_result = Vec::new();
            self.unify_call_type_args(return_type, expected, &mut from_result);
            for (var, ty) in from_result {
                match bindings.iter_mut().find(|(bound, _)| *bound == var) {
                    // A `Null<X>` argument where the result wants `X` passes as
                    // `X`: the variable is the non-null type.
                    Some((_, bound)) => {
                        let nullable_of_result = rebind_nullable
                            && matches!(
                                self.context.type_table.borrow().get(*bound).map(|t| &t.kind),
                                Some(TypeKind::Optional { inner_type }) if *inner_type == ty
                            );
                        if nullable_of_result {
                            *bound = ty;
                        }
                    }
                    None => bindings.push((var, ty)),
                }
            }
        }
        // Every variable the signature mentions, each bound and every
        // occurrence agreeing; anything else is left unspecialized rather
        // than specialized wrongly. Type parameter symbols are created in
        // declaration order, so their ids give the order type_args take.
        let mut mentioned = std::collections::BTreeSet::new();
        self.collect_type_param_symbols(fn_type, 0, &mut mentioned);
        // An argument never rebinds a parameter the receiver fixes.
        bindings.retain(|(var, _)| !is_fixed(var));
        let mut resolved: BTreeMap<SymbolId, TypeId> = fixed.iter().copied().collect();
        // Int and Float bound to one variable unify to Float, as in Haxe. Not
        // when the Float is an array element: an array filled through Dynamic
        // may hold raw Ints its Float reads cannot tell apart.
        let (int_t, float_t) = {
            let tt = self.context.type_table.borrow();
            (tt.int_type(), tt.float_type())
        };
        let float_element = arguments.iter().any(|a| {
            a.expr_type == float_t && matches!(a.kind, TypedExpressionKind::ArrayAccess { .. })
        });
        let mut direct_vars = std::collections::BTreeSet::new();
        let mut nested_vars = std::collections::BTreeSet::new();
        for param in &params {
            if let Some(TypeKind::TypeParameter { symbol_id, .. }) = self
                .context
                .type_table
                .borrow()
                .get(*param)
                .map(|t| &t.kind)
            {
                direct_vars.insert(*symbol_id);
            } else {
                self.collect_type_param_symbols(*param, 0, &mut nested_vars);
            }
        }
        direct_vars.retain(|var| !nested_vars.contains(var));
        let nullable_numeric = |ty| {
            let tt = self.context.type_table.borrow();
            let mut ty = ty;
            let mut nullable = false;
            for _ in 0..16 {
                match tt.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    Some(TypeKind::Optional { inner_type }) => {
                        nullable = true;
                        ty = *inner_type;
                    }
                    Some(TypeKind::Int) => return Some((nullable, false)),
                    Some(TypeKind::Float) => return Some((nullable, true)),
                    _ => return None,
                }
            }
            None
        };
        let dynamic = self.context.type_table.borrow().dynamic_type();
        // A direct erased T retains nullable floating-point boxes. Container element
        // representations and a result depending on T keep their own inference.
        let boxed_nullable_vars: std::collections::BTreeSet<_> = bindings
            .iter()
            .filter(|(var, ty)| {
                !result_depends_on_parameters
                    && direct_vars.contains(var)
                    && nullable_numeric(*ty).is_some_and(|(nullable, _)| nullable)
                    && bindings.iter().any(|(other_var, other_ty)| {
                        other_var == var
                            && nullable_numeric(*other_ty).is_some_and(|(_, float)| float)
                    })
            })
            .map(|(var, _)| *var)
            .collect();
        for (var, ty) in bindings {
            let ty = if boxed_nullable_vars.contains(&var) && nullable_numeric(ty).is_some() {
                dynamic
            } else {
                ty
            };
            let prev = *resolved.entry(var).or_insert(ty);
            if prev == ty {
                continue;
            }
            // An explicitly Dynamic container keeps boxed elements even when
            // another argument supplies a concrete value for the same parameter.
            // `Any` unifies with every type as Dynamic does, `Null<>` of
            // either too.
            if self.is_dynamic_like(prev) || self.is_dynamic_like(ty) {
                resolved.insert(var, dynamic);
                continue;
            }
            if !float_element
                && ((prev == int_t && ty == float_t) || (prev == float_t && ty == int_t))
            {
                resolved.insert(var, float_t);
                continue;
            }
            // `T` and `Null<T>` unify to `Null<T>`.
            if let Some(nullable) = self.nullable_of_either(prev, ty) {
                resolved.insert(var, nullable);
                continue;
            }
            // Another signature's parameter left open, which Haxe would have
            // resolved from later use, takes the concrete type beside it.
            if self.is_open_type_param(ty) {
                continue;
            }
            if self.is_open_type_param(prev) {
                resolved.insert(var, ty);
                continue;
            }
            // An abstract bound first keeps the variable; a later primitive
            // converts to it through the abstract's `from`, as Haxe unifies.
            if direct_vars.contains(&var) && self.abstract_from_source(prev, ty).is_some() {
                continue;
            }
            if direct_vars.contains(&var) {
                let table = self.context.type_table.borrow();
                let common_interface = match (
                    table.get(prev).map(|t| &t.kind),
                    table.get(ty).map(|t| &t.kind),
                ) {
                    (
                        Some(TypeKind::Interface {
                            symbol_id: interface,
                            ..
                        }),
                        Some(
                            TypeKind::Class {
                                symbol_id: source, ..
                            }
                            | TypeKind::Interface {
                                symbol_id: source, ..
                            },
                        ),
                    ) if self.type_declares_interface(*source, *interface) => Some(prev),
                    _ => None,
                };
                if let Some(common) = common_interface {
                    resolved.insert(var, common);
                    continue;
                }
            }
            return Vec::new();
        }
        // Mixed Float/Dynamic arguments use boxes to preserve value tags, as
        // do Int and Bool for a bare T met by a parameter annotated Dynamic:
        // that one holds a box no scalar slot reads. A result involving T
        // retains the type inferred by its caller.
        let bool_t = self.context.type_table.borrow().bool_type();
        for (declared, argument) in params.iter().zip(arguments.iter()) {
            if let Some(var) = self
                .dynamic_bound_var(*declared, argument.expr_type, 0)
                .filter(|var| !is_fixed(var))
            {
                let bound = resolved.get(&var).copied();
                let annotated_dynamic = direct_vars.contains(&var)
                    && matches!(
                        argument.kind,
                        TypedExpressionKind::Variable { symbol_id }
                            if self.annotated_dynamic_params.contains(&symbol_id)
                    );
                if !result_depends_on_parameters
                    && (bound == Some(float_t)
                        || (annotated_dynamic && (bound == Some(int_t) || bound == Some(bool_t))))
                    && matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(*declared)
                            .map(|t| &t.kind),
                        Some(TypeKind::TypeParameter { .. })
                    )
                {
                    resolved.insert(var, dynamic);
                } else {
                    resolved.entry(var).or_insert(dynamic);
                }
            }
        }
        if resolved.is_empty() || mentioned.iter().any(|v| !resolved.contains_key(v)) {
            return Vec::new();
        }
        mentioned.iter().map(|v| resolved[v]).collect()
    }

    /// Arguments use the inferred specialization's representation: Float
    /// widens Int, and Dynamic boxes concrete values.
    fn coerce_inferred_call_arguments(
        &self,
        callee_symbol: SymbolId,
        type_arguments: &[TypeId],
        arguments: &mut [TypedExpression],
    ) {
        self.coerce_inferred_call_arguments_with(callee_symbol, type_arguments, arguments, true);
    }

    /// `chain_abstract_from` lets a primitive convert through an abstract's
    /// `@:from` when the binding made its target an abstract.
    fn coerce_inferred_call_arguments_with(
        &self,
        callee_symbol: SymbolId,
        type_arguments: &[TypeId],
        arguments: &mut [TypedExpression],
        chain_abstract_from: bool,
    ) {
        use crate::tast::core::TypeKind;
        if type_arguments.is_empty() {
            return;
        }
        let Some(fn_type) = self
            .context
            .symbol_table
            .get_symbol(callee_symbol)
            .map(|s| s.type_id)
        else {
            return;
        };
        let params = match self
            .context
            .type_table
            .borrow()
            .get(fn_type)
            .map(|t| &t.kind)
        {
            Some(TypeKind::Function { params, .. }) => params.clone(),
            _ => return,
        };
        let mut mentioned = std::collections::BTreeSet::new();
        self.collect_type_param_symbols(fn_type, 0, &mut mentioned);
        if mentioned.len() != type_arguments.len() {
            return;
        }
        let bound: BTreeMap<SymbolId, TypeId> = mentioned
            .into_iter()
            .zip(type_arguments.iter().copied())
            .collect();
        let tt = self.context.type_table.borrow();
        let float = tt.float_type();
        for (formal, argument) in params.iter().zip(arguments.iter_mut()) {
            let Some(TypeKind::TypeParameter { symbol_id, .. }) = tt.get(*formal).map(|t| &t.kind)
            else {
                continue;
            };
            let Some(&target) = bound.get(symbol_id) else {
                continue;
            };
            if matches!(
                tt.get(target).map(|t| &t.kind),
                Some(TypeKind::TypeParameter { .. })
            ) && matches!(
                tt.get(argument.expr_type).map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            ) {
                argument.kind = TypedExpressionKind::Cast {
                    expression: Box::new(argument.clone()),
                    target_type: target,
                    cast_kind: CastKind::Implicit,
                };
                argument.expr_type = target;
                continue;
            }
            // A primitive for a variable bound to an abstract converts the
            // way `(v:A)` does, Int widening first when only Float is accepted.
            if chain_abstract_from
                && target != argument.expr_type
                && let Some(source) = self.abstract_from_source(target, argument.expr_type)
            {
                let mut inner = argument.clone();
                if source != inner.expr_type {
                    if let TypedExpressionKind::Literal {
                        value: LiteralValue::Int(n),
                    } = inner.kind
                    {
                        inner.kind = TypedExpressionKind::Literal {
                            value: LiteralValue::Float(n as f64),
                        };
                    } else {
                        inner.kind = TypedExpressionKind::Cast {
                            expression: Box::new(inner.clone()),
                            target_type: source,
                            cast_kind: CastKind::Implicit,
                        };
                    }
                    inner.expr_type = source;
                }
                argument.kind = TypedExpressionKind::Cast {
                    expression: Box::new(inner),
                    target_type: target,
                    cast_kind: CastKind::Checked,
                };
                argument.expr_type = target;
                continue;
            }
            if target != argument.expr_type
                && matches!(
                    tt.get(target).map(|t| &t.kind),
                    Some(TypeKind::Interface { .. })
                )
                && matches!(
                    tt.get(argument.expr_type).map(|t| &t.kind),
                    Some(TypeKind::Class { .. } | TypeKind::Interface { .. })
                )
            {
                let inner = argument.clone();
                argument.kind = TypedExpressionKind::Cast {
                    expression: Box::new(inner),
                    target_type: target,
                    cast_kind: CastKind::Implicit,
                };
                argument.expr_type = target;
                continue;
            }
            if target == tt.dynamic_type() && argument.expr_type != target {
                let inner = argument.clone();
                argument.kind = TypedExpressionKind::Cast {
                    expression: Box::new(inner),
                    target_type: target,
                    cast_kind: CastKind::Implicit,
                };
                argument.expr_type = target;
                continue;
            }
            if target != float {
                continue;
            }
            if let TypedExpressionKind::Literal {
                value: LiteralValue::Int(n),
            } = argument.kind
            {
                argument.kind = TypedExpressionKind::Literal {
                    value: LiteralValue::Float(n as f64),
                };
                argument.expr_type = float;
            } else if argument.expr_type == tt.int_type() {
                let inner = argument.clone();
                argument.kind = TypedExpressionKind::Cast {
                    expression: Box::new(inner),
                    target_type: float,
                    cast_kind: CastKind::Implicit,
                };
                argument.expr_type = float;
            }
        }
    }

    /// The type variable a formal binds when its argument carries only
    /// Dynamic where the variable sits: `T` or `Array<T>` against Dynamic.
    fn dynamic_bound_var(&self, declared: TypeId, actual: TypeId, depth: u32) -> Option<SymbolId> {
        use crate::tast::core::TypeKind;
        if depth > 8 {
            return None;
        }
        let tt = self.context.type_table.borrow();
        let (d, a) = (&tt.get(declared)?.kind, &tt.get(actual)?.kind);
        match (d, a) {
            (TypeKind::TypeParameter { symbol_id, .. }, TypeKind::Dynamic) => Some(*symbol_id),
            (
                TypeKind::Optional {
                    inner_type: declared,
                },
                TypeKind::Optional { inner_type: actual },
            ) => {
                let (declared, actual) = (*declared, *actual);
                drop(tt);
                self.dynamic_bound_var(declared, actual, depth + 1)
            }
            (TypeKind::Optional { inner_type }, _) => {
                let declared = *inner_type;
                drop(tt);
                self.dynamic_bound_var(declared, actual, depth + 1)
            }
            (TypeKind::Array { element_type }, TypeKind::Dynamic) if depth == 0 => {
                match tt.get(*element_type).map(|t| &t.kind) {
                    Some(TypeKind::TypeParameter { symbol_id, .. }) => Some(*symbol_id),
                    _ => None,
                }
            }
            (TypeKind::Array { element_type: de }, TypeKind::Array { element_type: ae }) => {
                let (de, ae) = (*de, *ae);
                drop(tt);
                self.dynamic_bound_var(de, ae, depth + 1)
            }
            _ => None,
        }
    }

    /// Type arguments for a static call when one of the callee's type
    /// variables appears only nested in its parameters (`Iterable<A>`): the
    /// monomorphizer infers a variable only from a parameter that is exactly
    /// it, so everything else keeps that inference.
    fn structural_call_type_arguments(
        &self,
        callee_symbol: SymbolId,
        arguments: &mut [TypedExpression],
    ) -> Vec<TypeId> {
        use crate::tast::core::TypeKind;
        let inferred = self.infer_call_type_arguments(callee_symbol, arguments);
        self.coerce_inferred_call_arguments(callee_symbol, &inferred, arguments);
        let Some(fn_type) = self
            .context
            .symbol_table
            .get_symbol(callee_symbol)
            .map(|s| s.type_id)
            .filter(|t| t.is_valid())
        else {
            return Vec::new();
        };
        let (params, return_type) = match self
            .context
            .type_table
            .borrow()
            .get(fn_type)
            .map(|t| &t.kind)
        {
            Some(TypeKind::Function {
                params,
                return_type,
                ..
            }) => (params.clone(), *return_type),
            _ => return Vec::new(),
        };
        let mut mentioned = std::collections::BTreeSet::new();
        for p in &params {
            self.collect_type_param_symbols(*p, 0, &mut mentioned);
        }
        // A parameter only the result names can be bound by the call's context.
        let context_binds_result = self.call_result_hint.is_some() && {
            let mut in_result = std::collections::BTreeSet::new();
            self.collect_type_param_symbols(return_type, 0, &mut in_result);
            !in_result.is_subset(&mentioned)
        };
        let direct: std::collections::BTreeSet<SymbolId> = {
            let tt = self.context.type_table.borrow();
            params
                .iter()
                .filter_map(|p| match tt.get(*p).map(|t| &t.kind) {
                    Some(TypeKind::TypeParameter { symbol_id, .. }) => Some(*symbol_id),
                    _ => None,
                })
                .collect()
        };
        // The monomorphizer reads a variable off a direct parameter's
        // argument only when that argument is a primitive.
        let primitive_directs = {
            let tt = self.context.type_table.borrow();
            params.iter().zip(arguments.iter()).all(|(p, a)| {
                !matches!(
                    tt.get(*p).map(|t| &t.kind),
                    Some(TypeKind::TypeParameter { .. })
                ) || matches!(
                    tt.get(a.expr_type).map(|t| &t.kind),
                    Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::String)
                )
            })
        };
        let generic_callback = params.iter().any(|param| {
            let functional = {
                let tt = self.context.type_table.borrow();
                matches!(
                    tt.get(Self::resolve_alias_chain(&tt, *param))
                        .map(|ty| &ty.kind),
                    Some(TypeKind::Function { .. })
                )
            };
            if !functional {
                return false;
            }
            let mut callback_params = std::collections::BTreeSet::new();
            self.collect_type_param_symbols(*param, 0, &mut callback_params);
            !callback_params.is_empty()
        });
        if mentioned.is_subset(&direct)
            && primitive_directs
            && !generic_callback
            && !context_binds_result
        {
            return Vec::new();
        }
        // A structure argument (`{iterator: ..}`) for a generic parameter is
        // iterated through the runtime's stepper, whose values the erased
        // body already reads.
        let structural_argument = params.iter().zip(arguments.iter()).any(|(p, a)| {
            let mut vars = std::collections::BTreeSet::new();
            self.collect_type_param_symbols(*p, 0, &mut vars);
            !vars.is_empty()
                && matches!(
                    self.context
                        .type_table
                        .borrow()
                        .get(a.expr_type)
                        .map(|t| &t.kind),
                    Some(TypeKind::Anonymous { .. })
                )
        });
        if structural_argument {
            return Vec::new();
        }
        self.infer_call_type_arguments(callee_symbol, arguments)
    }

    fn mentions_type_param(&self, ty: TypeId) -> bool {
        self.type_mentions_type_param(&self.context.type_table.borrow(), ty)
    }

    /// A call's return type with the type arguments it was specialized with
    /// in place of the callee's type variables.
    fn return_type_with_type_args(
        &self,
        callee_symbol: SymbolId,
        type_arguments: &[TypeId],
        ret: TypeId,
    ) -> TypeId {
        if type_arguments.is_empty() {
            return ret;
        }
        let Some(fn_type) = self
            .context
            .symbol_table
            .get_symbol(callee_symbol)
            .map(|s| s.type_id)
        else {
            return ret;
        };
        let declared_ret = match self
            .context
            .type_table
            .borrow()
            .get(fn_type)
            .map(|t| &t.kind)
        {
            Some(crate::tast::core::TypeKind::Function { return_type, .. }) => *return_type,
            _ => return ret,
        };
        let mut mentioned = std::collections::BTreeSet::new();
        self.collect_type_param_symbols(fn_type, 0, &mut mentioned);
        if mentioned.len() != type_arguments.len() {
            return ret;
        }
        let bindings: Vec<(SymbolId, TypeId)> = mentioned
            .into_iter()
            .zip(type_arguments.iter().copied())
            .collect();
        let substituted = self.substitute_alias_args(declared_ret, &bindings);
        let mut left = std::collections::BTreeSet::new();
        self.collect_type_param_symbols(substituted, 0, &mut left);
        if left.is_empty() { substituted } else { ret }
    }

    /// The type parameters a type mentions anywhere inside it.
    pub(crate) fn collect_type_param_symbols(
        &self,
        ty: TypeId,
        depth: u32,
        out: &mut std::collections::BTreeSet<SymbolId>,
    ) {
        crate::tast::type_substitution::TypeSubstitutions {
            type_table: self.context.type_table,
            symbol_table: self.context.symbol_table,
            class_type_params: Some(&self.class_type_params),
        }
        .collect_type_param_symbols(ty, depth, out)
    }

    /// A class literal carries its instance type; `Class<T>` binds T to that
    /// type, as an enum literal binds `Enum<T>`.
    fn class_literal_parameter(
        &self,
        declared: TypeId,
        argument: &TypedExpression,
    ) -> Option<TypeId> {
        let TypedExpressionKind::Variable { symbol_id } = argument.kind else {
            return None;
        };
        let symbol = self.context.symbol_table.get_symbol(symbol_id)?;
        let wrapper = match symbol.kind {
            SymbolKind::Class | SymbolKind::TypeAlias => "Class",
            SymbolKind::Enum => "Enum",
            _ => return None,
        };
        let table = self.context.type_table.borrow();
        let actual = Self::resolve_alias_chain(&table, argument.expr_type);
        let literal = match wrapper {
            "Enum" => matches!(
                table.get(actual).map(|ty| &ty.kind),
                Some(TypeKind::Enum { .. })
            ),
            _ => matches!(
                table.get(actual).map(|ty| &ty.kind),
                Some(TypeKind::Class { .. } | TypeKind::String | TypeKind::Array { .. })
            ),
        };
        if !literal {
            return None;
        }
        let declared = Self::resolve_alias_chain(&table, declared);
        let (owner, arguments) = match table.get(declared).map(|ty| &ty.kind) {
            Some(TypeKind::Class {
                symbol_id,
                type_args,
            })
            | Some(TypeKind::Abstract {
                symbol_id,
                type_args,
                ..
            }) => (*symbol_id, type_args),
            _ => return None,
        };
        let owner = self.context.symbol_table.get_symbol(owner)?;
        let name = owner.qualified_name.unwrap_or(owner.name);
        if self.context.string_interner.get(name) != Some(wrapper) {
            return None;
        }
        match arguments.as_slice() {
            [parameter] => Some(*parameter),
            _ => None,
        }
    }

    /// Infer concrete argument bindings without binding another generic parameter.
    pub(crate) fn unify_type_args(
        &self,
        declared: TypeId,
        actual: TypeId,
        depth: u32,
        out: &mut Vec<(SymbolId, TypeId)>,
    ) {
        self.unify_type_args_inner(declared, actual, depth, out, false);
    }

    pub(crate) fn unify_call_type_args(
        &self,
        declared: TypeId,
        actual: TypeId,
        bindings: &mut Vec<(SymbolId, TypeId)>,
    ) {
        self.unify_type_args_inner(declared, actual, 0, bindings, true);
        // An unbound callee parameter is not a parameter of its caller.
        bindings.retain(|(_, actual)| {
            let table = self.context.type_table.borrow();
            let Some(TypeKind::TypeParameter { symbol_id, .. }) =
                table.get(*actual).map(|ty| &ty.kind)
            else {
                return true;
            };
            self.context
                .symbol_table
                .get_symbol(*symbol_id)
                .is_some_and(|symbol| {
                    self.context.resolve_type_parameter(symbol.name) == Some(*actual)
                })
        });
    }

    /// Validate fixed cast-source arguments and fields after generic substitution.
    fn abstract_source_accepts(&self, source: TypeId, actual: TypeId, depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        let (source, actual, expected, supplied) = {
            let table = self.context.type_table.borrow();
            let source = Self::resolve_alias_chain(&table, source);
            let actual = Self::resolve_alias_chain(&table, actual);
            if source == actual {
                return true;
            }
            let (Some(expected), Some(supplied)) = (table.get(source), table.get(actual)) else {
                return false;
            };
            (source, actual, expected.kind.clone(), supplied.kind.clone())
        };
        let accepts =
            |expected, supplied| self.abstract_source_accepts(expected, supplied, depth + 1);
        match (&expected, &supplied) {
            (TypeKind::Array { element_type: e }, TypeKind::Array { element_type: a })
            | (TypeKind::Optional { inner_type: e }, TypeKind::Optional { inner_type: a }) => {
                accepts(*e, *a)
            }
            (
                TypeKind::Class {
                    symbol_id: e,
                    type_args: ep,
                },
                TypeKind::Class {
                    symbol_id: a,
                    type_args: ap,
                },
            )
            | (
                TypeKind::Enum {
                    symbol_id: e,
                    type_args: ep,
                },
                TypeKind::Enum {
                    symbol_id: a,
                    type_args: ap,
                },
            )
            | (
                TypeKind::Abstract {
                    symbol_id: e,
                    type_args: ep,
                    ..
                },
                TypeKind::Abstract {
                    symbol_id: a,
                    type_args: ap,
                    ..
                },
            ) if e == a => ep.len() == ap.len() && ep.iter().zip(ap).all(|(e, a)| accepts(*e, *a)),
            (
                TypeKind::Anonymous { fields: expected },
                TypeKind::Anonymous { fields: supplied },
            ) => expected.iter().all(|field| {
                supplied
                    .iter()
                    .find(|actual| actual.name == field.name)
                    .map(|actual| accepts(field.type_id, actual.type_id))
                    .unwrap_or(field.optional)
            }),
            (
                TypeKind::Function {
                    params: ep,
                    return_type: er,
                    ..
                },
                TypeKind::Function {
                    params: ap,
                    return_type: ar,
                    ..
                },
            ) => {
                ep.len() == ap.len()
                    && ep.iter().zip(ap).all(|(e, a)| accepts(*a, *e))
                    && accepts(*er, *ar)
            }
            _ => {
                let mut checker = crate::tast::type_checker::TypeChecker::new(
                    &self.context.type_table,
                    &self.context.symbol_table,
                    &self.context.scope_tree,
                    &self.context.string_interner,
                );
                !matches!(
                    checker.check_compatibility(actual, source),
                    crate::tast::type_checker::TypeCompatibility::Incompatible
                )
            }
        }
    }

    /// What `iterator()` returning `iter` yields, bound against `element`.
    fn unify_iterator_element(
        &self,
        iter: TypeId,
        element: TypeId,
        depth: u32,
        out: &mut Vec<(SymbolId, TypeId)>,
        bind_parameters: bool,
    ) {
        use crate::tast::core::TypeKind;
        if depth > 8 {
            return;
        }
        let kind = self
            .context
            .type_table
            .borrow()
            .get(iter)
            .map(|t| t.kind.clone());
        match kind {
            Some(TypeKind::Anonymous { fields }) => {
                if let Some(f) = fields
                    .iter()
                    .find(|f| self.context.string_interner.get(f.name) == Some("next"))
                {
                    let ret = match self
                        .context
                        .type_table
                        .borrow()
                        .get(f.type_id)
                        .map(|t| &t.kind)
                    {
                        Some(TypeKind::Function { return_type, .. }) => Some(*return_type),
                        _ => None,
                    };
                    if let Some(ret) = ret {
                        self.unify_type_args_inner(ret, element, depth + 1, out, bind_parameters);
                    }
                }
            }
            Some(TypeKind::TypeAlias {
                symbol_id,
                target_type,
                type_args,
            }) => {
                let bindings = self.alias_bindings(symbol_id, &type_args);
                let expanded = self.substitute_alias_args(target_type, &bindings);
                if expanded != iter {
                    self.unify_iterator_element(expanded, element, depth + 1, out, bind_parameters);
                }
            }
            Some(TypeKind::Class {
                symbol_id,
                type_args,
            }) => {
                let resolved = self
                    .context
                    .type_table
                    .borrow()
                    .resolve_type_alias(symbol_id);
                if resolved != iter {
                    let bindings = self.alias_bindings(symbol_id, &type_args);
                    let expanded = self.substitute_alias_args(resolved, &bindings);
                    self.unify_iterator_element(expanded, element, depth + 1, out, bind_parameters);
                }
            }
            _ => {}
        }
    }

    /// A structure's method `name` matched against `Array<element>`'s method of
    /// that name: the positions where Array's signature writes `T`, either as
    /// an argument or as a callback's argument, bind against the element.
    fn unify_array_method_elements(
        &self,
        name: InternedString,
        method: TypeId,
        element: TypeId,
        depth: u32,
        out: &mut Vec<(SymbolId, TypeId)>,
        bind_parameters: bool,
    ) {
        use crate::tast::core::TypeKind;
        // (argument index, callback arity); arity 0 means the argument is T.
        let (index, callback_arity) = match self.context.string_interner.get(name) {
            Some("map" | "filter") => (0, 1),
            Some("sort") => (0, 2),
            Some("push" | "unshift" | "remove" | "contains" | "indexOf" | "lastIndexOf") => (0, 0),
            Some("insert") => (1, 0),
            _ => return,
        };
        let formal = {
            let tt = self.context.type_table.borrow();
            let Some(TypeKind::Function { params, .. }) = tt.get(method).map(|t| &t.kind) else {
                return;
            };
            let Some(&formal) = params.get(index) else {
                return;
            };
            if callback_arity == 0 {
                vec![formal]
            } else {
                match tt
                    .get(Self::resolve_alias_chain(&tt, formal))
                    .map(|t| &t.kind)
                {
                    Some(TypeKind::Function { params, .. }) if params.len() == callback_arity => {
                        params.clone()
                    }
                    _ => return,
                }
            }
        };
        for formal in formal {
            self.unify_type_args_inner(formal, element, depth + 1, out, bind_parameters);
        }
    }

    /// Walk a declared type and the actual beside it, recording what each
    /// type variable met. Structural, so `Array<T>` against `Array<Int>`
    /// reaches T, and `Iterable<T>` against `{ iterator: f }` reaches T
    /// through the alias's structure. Depth-bounded because a type can be
    /// cyclic.
    /// Calls and constructors preserve bindings to their caller's type parameters.
    pub(crate) fn unify_type_args_inner(
        &self,
        declared: TypeId,
        actual: TypeId,
        depth: u32,
        out: &mut Vec<(SymbolId, TypeId)>,
        bind_parameters: bool,
    ) {
        use crate::tast::core::TypeKind;
        if depth > 8 {
            return;
        }
        let (d, a) = {
            let table = self.context.type_table.borrow();
            let (Some(d), Some(a)) = (table.get(declared), table.get(actual)) else {
                return;
            };
            (d.kind.clone(), a.kind.clone())
        };
        // A `Null<C>` argument meets a structured formal through `C`; a bare
        // parameter still binds the nullable type itself.
        if let TypeKind::Optional { inner_type } = &a
            && !matches!(
                d,
                TypeKind::TypeParameter { .. } | TypeKind::Optional { .. }
            )
        {
            self.unify_type_args_inner(declared, *inner_type, depth + 1, out, bind_parameters);
            return;
        }
        // A protocol over Array<Dynamic> binds its element to Dynamic, not an
        // unconstrained parameter: iteration returns the array's boxed slots.
        if let (
            TypeKind::Class {
                symbol_id,
                type_args,
            }
            | TypeKind::TypeAlias {
                symbol_id,
                type_args,
                ..
            },
            TypeKind::Array { element_type },
        ) = (&d, &a)
            && type_args.len() == 1
            && self
                .context
                .symbol_table
                .get_symbol(*symbol_id)
                .and_then(|s| self.context.string_interner.get(s.name))
                .is_some_and(|name| matches!(name, "Iterable" | "Iterator"))
        {
            let table = self.context.type_table.borrow();
            if let (Some(TypeKind::TypeParameter { symbol_id, .. }), Some(TypeKind::Dynamic)) = (
                table.get(type_args[0]).map(|t| &t.kind),
                table.get(*element_type).map(|t| &t.kind),
            ) {
                out.push((*symbol_id, *element_type));
                return;
            }
        }
        // A concrete ArrayIterator<Dynamic> explicitly carries boxed elements.
        // This binds Iterator<T>'s T even though a bare Dynamic says nothing.
        if let (
            TypeKind::Class {
                symbol_id,
                type_args,
            }
            | TypeKind::TypeAlias {
                symbol_id,
                type_args,
                ..
            },
            TypeKind::Class {
                symbol_id: actual_symbol,
                type_args: actual_args,
            },
        ) = (&d, &a)
        {
            let name = |symbol| {
                self.context
                    .symbol_table
                    .get_symbol(symbol)
                    .and_then(|s| self.context.string_interner.get(s.name))
            };
            if name(*symbol_id) == Some("Iterator")
                && name(*actual_symbol) == Some("ArrayIterator")
                && type_args.len() == 1
                && actual_args.len() == 1
            {
                let table = self.context.type_table.borrow();
                if let (Some(TypeKind::TypeParameter { symbol_id, .. }), Some(TypeKind::Dynamic)) = (
                    table.get(type_args[0]).map(|t| &t.kind),
                    table.get(actual_args[0]).map(|t| &t.kind),
                ) {
                    out.push((*symbol_id, actual_args[0]));
                    return;
                }
            }
        }
        match (&d, &a) {
            // An actual that is a variable, or that carries no type of its
            // own, says nothing about T -- skip it rather than count it as
            // disagreement. `aeq([1,2,3], xs)` where `xs` inferred as
            // Array<Dynamic> still pins T from the first argument.
            (TypeKind::TypeParameter { symbol_id, .. }, _) => {
                let uninformative =
                    matches!(a, TypeKind::Dynamic | TypeKind::Unknown | TypeKind::Error)
                        || (!bind_parameters && matches!(a, TypeKind::TypeParameter { .. }));
                if !uninformative && (bind_parameters || declared != actual) {
                    out.push((*symbol_id, actual));
                }
            }
            (TypeKind::Array { element_type: de }, TypeKind::Array { element_type: ae }) => {
                self.unify_type_args_inner(*de, *ae, depth + 1, out, bind_parameters)
            }
            (
                TypeKind::Optional { inner_type: di, .. },
                TypeKind::Optional { inner_type: ai, .. },
            ) => self.unify_type_args_inner(*di, *ai, depth + 1, out, bind_parameters),
            // `Null<X>` accepts a plain X.
            (TypeKind::Optional { inner_type: di, .. }, _) => {
                self.unify_type_args_inner(*di, actual, depth + 1, out, bind_parameters)
            }
            (
                TypeKind::Function {
                    params: dp,
                    return_type: dr,
                    ..
                },
                TypeKind::Function {
                    params: ap,
                    return_type: ar,
                    ..
                },
            ) => {
                for (x, y) in dp.iter().zip(ap.iter()) {
                    self.unify_type_args_inner(*x, *y, depth + 1, out, bind_parameters);
                }
                self.unify_type_args_inner(*dr, *ar, depth + 1, out, bind_parameters);
            }
            (TypeKind::Anonymous { fields: df }, TypeKind::Anonymous { fields: af }) => {
                for f in df {
                    if let Some(g) = af.iter().find(|g| g.name == f.name) {
                        self.unify_type_args_inner(
                            f.type_id,
                            g.type_id,
                            depth + 1,
                            out,
                            bind_parameters,
                        );
                    }
                }
            }
            // A structure against an array: `iterator()` yields its elements,
            // and Array's own methods take them where `Array<T>` writes T.
            (TypeKind::Anonymous { fields: df }, TypeKind::Array { element_type }) => {
                for f in df {
                    self.unify_array_method_elements(
                        f.name,
                        f.type_id,
                        *element_type,
                        depth + 1,
                        out,
                        bind_parameters,
                    );
                }
                if let Some(f) = df
                    .iter()
                    .find(|f| self.context.string_interner.get(f.name) == Some("iterator"))
                {
                    let ret = match self
                        .context
                        .type_table
                        .borrow()
                        .get(f.type_id)
                        .map(|t| &t.kind)
                    {
                        Some(TypeKind::Function { return_type, .. }) => Some(*return_type),
                        _ => None,
                    };
                    if let Some(ret) = ret {
                        self.unify_iterator_element(
                            ret,
                            *element_type,
                            depth + 1,
                            out,
                            bind_parameters,
                        );
                    }
                }
            }
            // A structure against a class: the class's methods of those names.
            (TypeKind::Anonymous { fields: df }, TypeKind::Class { symbol_id, .. }) => {
                for f in df {
                    let Some(m) = self.resolve_class_method_symbol(*symbol_id, f.name) else {
                        continue;
                    };
                    let Some(mt) = self.context.symbol_table.get_symbol(m).map(|s| s.type_id)
                    else {
                        continue;
                    };
                    let mt = self.substitute_receiver_type(mt, actual);
                    self.unify_type_args_inner(f.type_id, mt, depth + 1, out, bind_parameters);
                }
            }
            // The same generic type on both sides: its arguments pair up.
            (
                TypeKind::TypeAlias {
                    symbol_id: ds,
                    type_args: da,
                    ..
                },
                TypeKind::TypeAlias {
                    symbol_id: as_,
                    type_args: aa,
                    ..
                },
            ) if ds == as_ => {
                for (x, y) in da.iter().zip(aa.iter()) {
                    self.unify_type_args_inner(*x, *y, depth + 1, out, bind_parameters);
                }
            }
            (
                TypeKind::Class {
                    symbol_id: ds,
                    type_args: da,
                }
                | TypeKind::Interface {
                    symbol_id: ds,
                    type_args: da,
                },
                TypeKind::Class {
                    symbol_id: as_,
                    type_args: aa,
                }
                | TypeKind::Interface {
                    symbol_id: as_,
                    type_args: aa,
                },
            )
            | (
                TypeKind::Enum {
                    symbol_id: ds,
                    type_args: da,
                },
                TypeKind::Enum {
                    symbol_id: as_,
                    type_args: aa,
                },
            )
            | (
                TypeKind::Abstract {
                    symbol_id: ds,
                    type_args: da,
                    ..
                },
                TypeKind::Abstract {
                    symbol_id: as_,
                    type_args: aa,
                    ..
                },
            ) if ds == as_ => {
                for (x, y) in da.iter().zip(aa.iter()) {
                    self.unify_type_args_inner(*x, *y, depth + 1, out, bind_parameters);
                }
            }
            // A from clause binds the formal's parameters through its accepted source.
            (
                TypeKind::Abstract {
                    symbol_id,
                    type_args,
                    ..
                },
                _,
            ) => {
                let Some((sources, _)) = self.abstract_casts.get(symbol_id) else {
                    return;
                };
                let Some(parameters) = self.context.symbol_table.get_class_type_params(*symbol_id)
                else {
                    return;
                };
                let substitutions: Vec<_> = {
                    let table = self.context.type_table.borrow();
                    parameters
                        .iter()
                        .zip(type_args)
                        .filter_map(|(parameter, argument)| {
                            match table.get(*parameter).map(|ty| &ty.kind) {
                                Some(TypeKind::TypeParameter { symbol_id, .. }) => {
                                    Some((*symbol_id, *argument))
                                }
                                _ => None,
                            }
                        })
                        .collect()
                };
                let mut mentioned = std::collections::BTreeSet::new();
                self.collect_type_param_symbols(declared, 0, &mut mentioned);
                for source in sources {
                    let source = self.substitute_alias_args(*source, &substitutions);
                    let mut bindings = Vec::new();
                    self.unify_type_args_inner(
                        source,
                        actual,
                        depth + 1,
                        &mut bindings,
                        bind_parameters,
                    );
                    bindings.retain(|(parameter, _)| mentioned.contains(parameter));
                    if bindings.is_empty() {
                        continue;
                    }
                    // Check fixed parts before accepting a partially bound source.
                    let concrete = self.substitute_alias_args(source, &bindings);
                    if self.abstract_source_accepts(concrete, actual, 0) {
                        out.extend(bindings);
                        break;
                    }
                }
            }
            // An abstract actual meets a formal of another kind through its `to`
            // casts: `ReadOnlyArray<Int>` is `Iterable<Int>`.
            (
                _,
                TypeKind::Abstract {
                    symbol_id,
                    type_args,
                    ..
                },
            ) => {
                let Some((_, targets)) = self.abstract_casts.get(symbol_id) else {
                    return;
                };
                let Some(parameters) = self.context.symbol_table.get_class_type_params(*symbol_id)
                else {
                    return;
                };
                let substitutions: Vec<_> = {
                    let table = self.context.type_table.borrow();
                    parameters
                        .iter()
                        .zip(type_args)
                        .filter_map(|(parameter, argument)| {
                            match table.get(*parameter).map(|ty| &ty.kind) {
                                Some(TypeKind::TypeParameter { symbol_id, .. }) => {
                                    Some((*symbol_id, *argument))
                                }
                                _ => None,
                            }
                        })
                        .collect()
                };
                for target in targets {
                    let target = self.substitute_alias_args(*target, &substitutions);
                    self.unify_type_args_inner(declared, target, depth + 1, out, bind_parameters);
                }
            }
            // An alias against anything else: its structure, with the alias's
            // own parameters bound to the arguments named here.
            (
                TypeKind::TypeAlias {
                    symbol_id,
                    target_type,
                    type_args,
                },
                _,
            ) => {
                let bindings = self.alias_bindings(*symbol_id, type_args);
                let expanded = self.substitute_alias_args(*target_type, &bindings);
                if expanded != declared {
                    self.unify_type_args_inner(expanded, actual, depth + 1, out, bind_parameters);
                }
            }
            // `Iterable<T>` / `Iterator<T>` against an array: T is its element.
            (
                TypeKind::Class {
                    symbol_id,
                    type_args,
                },
                TypeKind::Array { element_type },
            ) if type_args.len() == 1
                && self
                    .context
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|s| self.context.string_interner.get(s.name))
                    .is_some_and(|n| n == "Iterable" || n == "Iterator") =>
            {
                self.unify_type_args_inner(
                    type_args[0],
                    *element_type,
                    depth + 1,
                    out,
                    bind_parameters,
                )
            }
            // A typedef pre-registered as a class keeps that symbol kind; its
            // declaration is the alias to expand.
            (
                TypeKind::Class {
                    symbol_id,
                    type_args,
                },
                _,
            ) => {
                let (resolved, dynamic) = {
                    let tt = self.context.type_table.borrow();
                    (tt.resolve_type_alias(*symbol_id), tt.dynamic_type())
                };
                if resolved != declared && resolved != dynamic {
                    let bindings = self.alias_bindings(*symbol_id, type_args);
                    let expanded = self.substitute_alias_args(resolved, &bindings);
                    self.unify_type_args_inner(expanded, actual, depth + 1, out, bind_parameters);
                }
            }
            _ => {}
        }
    }

    /// A call's return type with every parameter the arguments bind
    /// structurally replaced (`array(it:Iterable<A>):Array<A>` called with a
    /// `{ iterator }` structure). Unchanged when nothing binds.
    pub(crate) fn bind_return_type_params(
        &self,
        ret: TypeId,
        method_symbol: SymbolId,
        arguments: &[TypedExpression],
    ) -> TypeId {
        let params = {
            let table = self.context.type_table.borrow();
            let Some(sym) = self.context.symbol_table.get_symbol(method_symbol) else {
                return ret;
            };
            match table.get(sym.type_id).map(|t| &t.kind) {
                Some(crate::tast::core::TypeKind::Function { params, .. }) => params.clone(),
                _ => return ret,
            }
        };
        let mut bindings = Vec::new();
        for (p, a) in params.iter().zip(arguments.iter()) {
            let declared = self.class_literal_parameter(*p, a).unwrap_or(*p);
            self.unify_call_type_args(declared, a.expr_type, &mut bindings);
        }
        // RAYZOR_BIND_TRACE=1 prints each call's parameter bindings.
        if std::env::var_os("RAYZOR_BIND_TRACE").is_some() {
            let f = |t: TypeId| {
                crate::tast::type_checker::format_type_for_error(
                    t,
                    &self.context.type_table,
                    &self.context.string_interner,
                )
            };
            eprintln!(
                "[BIND] method={:?} params={:?} args={:?} bindings={:?} ret={}",
                method_symbol,
                params.iter().map(|t| f(*t)).collect::<Vec<_>>(),
                arguments.iter().map(|a| f(a.expr_type)).collect::<Vec<_>>(),
                bindings,
                f(ret)
            );
        }
        if bindings.is_empty() {
            return ret;
        }
        self.substitute_alias_args(ret, &bindings)
    }

    /// `haxe.Rest<T>`'s symbol, resolved once through the type lowering.
    fn rest_symbol(&mut self) -> Option<SymbolId> {
        if let Some(sym) = self.rest_symbol_cache {
            return sym;
        }
        let span = parser::haxe_ast::Span::new(0, 0);
        let ast = parser::Type::Path {
            path: parser::TypePath {
                package: vec!["haxe".to_string()],
                name: "Rest".to_string(),
                sub: None,
            },
            params: vec![parser::Type::Path {
                path: parser::TypePath {
                    package: Vec::new(),
                    name: "Dynamic".to_string(),
                    sub: None,
                },
                params: Vec::new(),
                span,
            }],
            span,
        };
        let sym = self.lower_type(&ast).ok().and_then(|t| {
            match self.context.type_table.borrow().get(t).map(|i| &i.kind) {
                Some(crate::tast::core::TypeKind::Abstract { symbol_id, .. }) => Some(*symbol_id),
                _ => None,
            }
        });
        self.rest_symbol_cache = Some(sym);
        sym
    }

    /// `haxe.Rest<elem>`.
    pub(crate) fn rest_type_of(&mut self, elem: TypeId) -> Option<TypeId> {
        let sym = self.rest_symbol()?;
        Some(
            self.context
                .type_table
                .borrow_mut()
                .create_abstract_type(sym, None, vec![elem]),
        )
    }

    /// The element type when `ty` is `haxe.Rest<T>`.
    fn rest_elem_of(&self, ty: TypeId) -> Option<TypeId> {
        let tt = self.context.type_table.borrow();
        let crate::tast::core::TypeKind::Abstract {
            symbol_id,
            type_args,
            ..
        } = &tt.get(ty)?.kind
        else {
            return None;
        };
        let name = self
            .context
            .symbol_table
            .get_symbol(*symbol_id)
            .and_then(|s| self.context.string_interner.get(s.name))?;
        if name != "Rest" {
            return None;
        }
        type_args
            .first()
            .copied()
            .or_else(|| Some(tt.dynamic_type()))
    }

    /// Pack the arguments past the fixed formals into the `haxe.Rest<T>`
    /// array the last formal takes. A spread argument, already a Rest, and a
    /// call with too few arguments are left alone.
    /// Both types are primitives (Bool/Int/Float/String) and no Haxe
    /// conversion joins them.
    /// Which formal each argument binds, when Haxe skips optional formals the
    /// argument cannot be (`create(?name:String, job:()->Void)` called with a
    /// function): None when every argument binds in order. Only an argument
    /// whose shape cannot be an optional formal skips it, and only
    /// while formals outnumber the arguments left.
    fn skipped_optional_formals(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        formals: &[TypeId],
    ) -> Option<Vec<usize>> {
        let declared = self.callee_optional_params(callee).unwrap_or_default();
        self.skipped_optional_formals_for(&declared, args, formals)
    }

    /// `skipped_optional_formals` with the callee's optional flags given.
    pub(crate) fn skipped_optional_formals_for(
        &mut self,
        declared: &[bool],
        args: &[Expr],
        formals: &[TypeId],
    ) -> Option<Vec<usize>> {
        if args.len() >= formals.len()
            || formals
                .last()
                .is_some_and(|l| self.rest_elem_of(*l).is_some())
        {
            return None;
        }
        let mut map = Vec::with_capacity(args.len());
        let mut f = 0;
        let optional_at = |slf: &Self, g: usize| {
            declared.get(g) == Some(&true) || slf.is_optional_formal(formals[g])
        };
        for (i, arg) in args.iter().enumerate() {
            // The first later formal the argument can be, when every formal
            // before it is optional and enough formals remain for the rest.
            if f + 1 < formals.len()
                && formals.len() - f > args.len() - i
                && optional_at(self, f)
                && self.literal_cannot_be(arg, formals[f])
            {
                let mut g = f + 1;
                while g < formals.len() && formals.len() - g >= args.len() - i {
                    if !self.literal_cannot_be(arg, formals[g]) {
                        f = g;
                        break;
                    }
                    if !optional_at(self, g) {
                        break;
                    }
                    g += 1;
                }
            }
            if f >= formals.len() {
                return None;
            }
            map.push(f);
            f += 1;
        }
        map.iter().enumerate().any(|(i, f)| i != *f).then_some(map)
    }

    /// Which parameters a static or same-class callee declares optional.
    fn callee_optional_params(&mut self, callee: &Expr) -> Option<Vec<bool>> {
        let (class, method, is_static) = match &callee.kind {
            ExprKind::Field { expr, field, .. } => {
                let class_name = match &expr.kind {
                    ExprKind::Ident(n) => n,
                    ExprKind::Field { field, .. } => field,
                    _ => return None,
                };
                let id = self.context.intern_string(class_name);
                let class = self.resolve_class_like_symbol_by_name(id)?;
                (class, field, true)
            }
            ExprKind::Ident(name) => {
                let class = *self.context.class_context_stack.last()?;
                let id = self.context.intern_string(name);
                let method = self.resolve_class_method_symbol(class, id)?;
                let is_static = self
                    .context
                    .symbol_table
                    .get_symbol(method)?
                    .flags
                    .contains(crate::tast::symbols::SymbolFlags::STATIC);
                (class, name, is_static)
            }
            _ => return None,
        };
        let method = self.context.intern_string(method);
        Some(
            self.resolve_declared_method_sig(class, method, is_static)?
                .optional,
        )
    }

    fn is_optional_formal(&self, formal: TypeId) -> bool {
        matches!(
            self.context
                .type_table
                .borrow()
                .get(formal)
                .map(|t| &t.kind),
            Some(TypeKind::Optional { .. })
        )
    }

    /// A function literal, a `.bind(..)`, or a local declared with a function type.
    fn is_function_value(&self, arg: &Expr) -> bool {
        match &arg.kind {
            ExprKind::Function(_) | ExprKind::Arrow { .. } => true,
            ExprKind::Call { expr, .. } => {
                matches!(&expr.kind, ExprKind::Field { field, .. } if field == "bind")
            }
            ExprKind::Ident(name) => {
                let id = self.context.string_interner.intern(name);
                let Some(symbol) = self
                    .resolve_symbol_in_scope_hierarchy(id)
                    .and_then(|s| self.context.symbol_table.get_symbol(s))
                else {
                    return false;
                };
                matches!(
                    symbol.kind,
                    crate::tast::symbols::SymbolKind::Variable
                        | crate::tast::symbols::SymbolKind::Parameter
                ) && matches!(
                    self.context
                        .type_table
                        .borrow()
                        .get(symbol.type_id)
                        .map(|t| &t.kind),
                    Some(TypeKind::Function { .. })
                )
            }
            _ => false,
        }
    }

    fn literal_cannot_be(&self, arg: &Expr, formal: TypeId) -> bool {
        let mut arg = arg;
        while let ExprKind::Paren(inner) = &arg.kind {
            arg = inner;
        }
        let function_value = self.is_function_value(arg);
        let tt = self.context.type_table.borrow();
        let mut ty = formal;
        for _ in 0..4 {
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                _ => break,
            }
        }
        let Some(kind) = tt.get(ty).map(|t| &t.kind) else {
            return false;
        };
        let scalar = matches!(
            kind,
            TypeKind::String | TypeKind::Int | TypeKind::Float | TypeKind::Bool
        );
        if function_value {
            return scalar || matches!(kind, TypeKind::Anonymous { .. } | TypeKind::Array { .. });
        }
        match &arg.kind {
            ExprKind::Ident(_) => match self.identifier_value_type(arg) {
                Some(value) => self.value_type_cannot_be(value, ty),
                None => false,
            },
            ExprKind::Object(_) => scalar || matches!(kind, TypeKind::Function { .. }),
            ExprKind::String(_) => matches!(
                kind,
                TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::Function { .. }
            ),
            _ => false,
        }
    }

    /// The declared type of a local or parameter named by `arg`.
    fn identifier_value_type(&self, arg: &Expr) -> Option<TypeId> {
        let ExprKind::Ident(name) = &arg.kind else {
            return None;
        };
        let id = self.context.string_interner.intern(name);
        let symbol = self
            .resolve_symbol_in_scope_hierarchy(id)
            .and_then(|s| self.context.symbol_table.get_symbol(s))?;
        matches!(
            symbol.kind,
            crate::tast::symbols::SymbolKind::Variable
                | crate::tast::symbols::SymbolKind::Parameter
        )
        .then_some(symbol.type_id)
    }

    /// Whether a value of type `value` can never be passed for `formal`
    /// (already stripped of optionality and aliases). Only clear category
    /// mismatches count; anything uncertain is "can be".
    fn value_type_cannot_be(&self, value: TypeId, formal: TypeId) -> bool {
        let tt = self.context.type_table.borrow();
        let strip = |mut ty: TypeId| {
            for _ in 0..4 {
                match tt.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            ty
        };
        let (value, formal) = (strip(value), strip(formal));
        let (Some(v), Some(f)) = (
            tt.get(value).map(|t| &t.kind),
            tt.get(formal).map(|t| &t.kind),
        ) else {
            return false;
        };
        let scalar = |k: &TypeKind| {
            matches!(
                k,
                TypeKind::String | TypeKind::Int | TypeKind::Float | TypeKind::Bool
            )
        };
        let object =
            |k: &TypeKind| matches!(k, TypeKind::Class { .. } | TypeKind::Interface { .. });
        match f {
            TypeKind::Array { .. } => {
                scalar(v) || object(v) || matches!(v, TypeKind::Function { .. })
            }
            f if scalar(f) => {
                object(v) || matches!(v, TypeKind::Array { .. } | TypeKind::Function { .. })
            }
            TypeKind::Function { .. } => {
                scalar(v) || object(v) || matches!(v, TypeKind::Array { .. })
            }
            TypeKind::Anonymous { .. } => {
                scalar(v) || matches!(v, TypeKind::Array { .. } | TypeKind::Function { .. })
            }
            TypeKind::Class {
                symbol_id: want, ..
            } => match v {
                TypeKind::Class {
                    symbol_id: have, ..
                } if have == want => false,
                TypeKind::Class { .. } => {
                    drop(tt);
                    let mut checker = crate::tast::TypeChecker::new(
                        self.context.type_table,
                        self.context.symbol_table,
                        self.context.scope_tree,
                        self.context.string_interner,
                    );
                    checker.check_compatibility(value, formal)
                        == crate::tast::type_checker::TypeCompatibility::Incompatible
                }
                v => scalar(v) || matches!(v, TypeKind::Array { .. } | TypeKind::Function { .. }),
            },
            _ => false,
        }
    }

    fn primitive_mismatch(&self, arg: TypeId, formal: TypeId) -> bool {
        let shape = |mut ty: TypeId| -> Option<u8> {
            let tt = self.context.type_table.borrow();
            for _ in 0..4 {
                match tt.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Bool) => Some(0),
                Some(TypeKind::Int) => Some(1),
                Some(TypeKind::Float) => Some(2),
                Some(TypeKind::String) => Some(3),
                _ => None,
            }
        };
        match (shape(arg), shape(formal)) {
            (Some(a), Some(f)) => a != f && !(a == 1 && f == 2),
            _ => false,
        }
    }

    /// Whether a type is, or is built over, a type parameter.
    pub(crate) fn type_mentions_type_param(&self, tt: &crate::tast::TypeTable, ty: TypeId) -> bool {
        match tt.get(ty).map(|t| &t.kind) {
            Some(TypeKind::TypeParameter { .. }) => true,
            Some(TypeKind::Array { element_type }) => {
                self.type_mentions_type_param(tt, *element_type)
            }
            Some(TypeKind::Optional { inner_type }) => {
                self.type_mentions_type_param(tt, *inner_type)
            }
            Some(TypeKind::Function {
                params,
                return_type,
                ..
            }) => {
                params.iter().any(|p| self.type_mentions_type_param(tt, *p))
                    || self.type_mentions_type_param(tt, *return_type)
            }
            Some(TypeKind::Class { type_args, .. })
            | Some(TypeKind::Interface { type_args, .. })
            | Some(TypeKind::Abstract { type_args, .. })
            | Some(TypeKind::GenericInstance { type_args, .. }) => type_args
                .iter()
                .any(|a| self.type_mentions_type_param(tt, *a)),
            _ => false,
        }
    }

    /// Bind the type parameters a formal mentions to what the actual argument
    /// has in their place: a bare `T` to the argument's type, `Array<T>` to
    /// the element type, a generic's arguments position by position.
    pub(crate) fn bind_type_params(
        &self,
        formal: TypeId,
        actual: TypeId,
        out: &mut BTreeMap<SymbolId, TypeId>,
    ) {
        let mut found = Vec::new();
        self.unify_type_args(formal, actual, 0, &mut found);
        for (var, ty) in found {
            out.entry(var).or_insert(ty);
        }
    }

    /// `ty` with every bound type parameter replaced. Arrays, optionals and
    /// function types are rebuilt; a generic's arguments are left as they are.
    pub(crate) fn substitute_bound_type_params(
        &self,
        ty: TypeId,
        bindings: &BTreeMap<SymbolId, TypeId>,
    ) -> TypeId {
        if bindings.is_empty() {
            return ty;
        }
        let kind = self
            .context
            .type_table
            .borrow()
            .get(ty)
            .map(|t| t.kind.clone());
        match kind {
            Some(TypeKind::TypeParameter { symbol_id, .. }) => {
                bindings.get(&symbol_id).copied().unwrap_or(ty)
            }
            Some(TypeKind::Array { element_type }) => {
                let e = self.substitute_bound_type_params(element_type, bindings);
                if e == element_type {
                    ty
                } else {
                    self.context.type_table.borrow_mut().create_array_type(e)
                }
            }
            Some(TypeKind::Optional { inner_type }) => {
                let i = self.substitute_bound_type_params(inner_type, bindings);
                if i == inner_type {
                    ty
                } else {
                    self.context.type_table.borrow_mut().create_optional_type(i)
                }
            }
            Some(TypeKind::Function {
                params,
                return_type,
                effects,
                labels,
            }) => {
                let new_params: Vec<TypeId> = params
                    .iter()
                    .map(|p| self.substitute_bound_type_params(*p, bindings))
                    .collect();
                let new_ret = self.substitute_bound_type_params(return_type, bindings);
                if new_params == params && new_ret == return_type {
                    ty
                } else {
                    self.context
                        .type_table
                        .borrow_mut()
                        .create_labelled_function_type(new_params, new_ret, effects, labels)
                }
            }
            _ => ty,
        }
    }

    /// Arguments completed for a callee whose last formal is an omitted
    /// `?pos:haxe.PosInfos`: Haxe passes the call site's position there, and
    /// null for the optional formals before it.
    pub(crate) fn append_pos_infos(
        &self,
        mut args: Vec<TypedExpression>,
        formals: Option<&[TypeId]>,
        call: &Expr,
    ) -> Vec<TypedExpression> {
        let Some(formals) = formals else {
            return args;
        };
        let takes_pos = formals.last().is_some_and(|formal| {
            crate::tast::type_resolution::is_pos_infos(
                &self.context.type_table.borrow(),
                &*self.context.symbol_table,
                &*self.context.string_interner,
                *formal,
            )
        });
        if !takes_pos || args.len() >= formals.len() {
            return args;
        }
        let location = self.context.create_location_from_span(call.span);
        while args.len() + 1 < formals.len() {
            args.push(TypedExpression {
                kind: TypedExpressionKind::Null,
                expr_type: self.context.type_table.borrow().dynamic_type(),
                usage: VariableUsage::Copy,
                lifetime_id: crate::tast::LifetimeId::first(),
                source_location: location,
                metadata: ExpressionMetadata::default(),
            });
        }
        args.push(self.pos_infos_at(location));
        args
    }

    /// The `haxe.PosInfos` of a call at `location` in the code lowering now.
    pub(crate) fn pos_infos_at(&self, location: SourceLocation) -> TypedExpression {
        let interner = &*self.context.string_interner;
        let package = self
            .context
            .current_package
            .and_then(|p| self.context.namespace_resolver.get_package(p))
            .map(|p| {
                p.full_path
                    .iter()
                    .filter_map(|s| interner.get(*s))
                    .collect::<Vec<_>>()
                    .join(".")
            })
            .unwrap_or_default();
        let class = self
            .context
            .class_context_stack
            .last()
            .and_then(|class| self.context.symbol_table.get_symbol(*class))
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
            .current_method_name
            .and_then(|name| interner.get(name))
            .unwrap_or_default();
        crate::tast::type_resolution::pos_infos_literal(
            self.context.type_table,
            interner,
            &self.pos_file_name,
            &class,
            method,
            location,
        )
    }

    pub(crate) fn pack_rest_args(
        &mut self,
        mut args: Vec<TypedExpression>,
        formals: Option<&[TypeId]>,
        call: &Expr,
    ) -> Vec<TypedExpression> {
        let Some(formals) = formals else {
            return args;
        };
        let Some(&last) = formals.last() else {
            return args;
        };
        let Some(elem) = self.rest_elem_of(last) else {
            return args;
        };
        let fixed = formals.len() - 1;
        let location = self.context.create_location_from_span(call.span);
        // An argument of another primitive type skips an optional scalar
        // formal (`foo("x")` on `?b:Bool, ...rest:String`): a Haxe program
        // that typechecks has no other reading of the mismatch.
        let mut i = 0;
        while i < fixed && i < args.len() {
            if self.primitive_mismatch(args[i].expr_type, formals[i]) {
                args.insert(
                    i,
                    TypedExpression {
                        kind: TypedExpressionKind::Null,
                        expr_type: self.context.type_table.borrow().dynamic_type(),
                        usage: VariableUsage::Copy,
                        lifetime_id: crate::tast::LifetimeId::first(),
                        source_location: location.clone(),
                        metadata: ExpressionMetadata::default(),
                    },
                );
            }
            i += 1;
        }
        // Omitted optional fixed formals travel as null, so the rest array
        // still lands in its own slot.
        while args.len() < fixed {
            args.push(TypedExpression {
                kind: TypedExpressionKind::Null,
                expr_type: self.context.type_table.borrow().dynamic_type(),
                usage: VariableUsage::Copy,
                lifetime_id: crate::tast::LifetimeId::first(),
                source_location: location.clone(),
                metadata: ExpressionMetadata::default(),
            });
        }
        if args.len() == formals.len() && self.rest_elem_of(args[fixed].expr_type).is_some() {
            return args;
        }
        let mut tail = args.split_off(fixed);
        let (elem, last) = if self.context.type_table.borrow().is_type_parameter(elem) {
            let mut bindings = BTreeMap::new();
            for (formal, arg) in formals.iter().zip(&args) {
                self.bind_type_params(*formal, arg.expr_type, &mut bindings);
            }
            let bound = self.substitute_bound_type_params(elem, &bindings);
            let elem = if bound != elem {
                bound
            } else {
                let tt = self.context.type_table.borrow();
                let first = tail.first().map_or(tt.dynamic_type(), |a| a.expr_type);
                if tail.iter().all(|a| a.expr_type == first) {
                    first
                } else if tail
                    .iter()
                    .all(|a| a.expr_type == tt.int_type() || a.expr_type == tt.float_type())
                {
                    tt.float_type()
                } else {
                    tt.dynamic_type()
                }
            };
            (elem, self.rest_type_of(elem).unwrap_or(last))
        } else {
            (elem, last)
        };
        // Numeric rest arrays use one element representation, including Int tails.
        tail = tail
            .into_iter()
            .map(|a| self.retype_literal_to(a, elem))
            .collect();
        let array_ty = self.context.type_table.borrow_mut().create_array_type(elem);
        let literal = TypedExpression {
            expr_type: array_ty,
            kind: TypedExpressionKind::ArrayLiteral { elements: tail },
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location.clone(),
            metadata: ExpressionMetadata::default(),
        };
        args.push(TypedExpression {
            expr_type: last,
            kind: TypedExpressionKind::Cast {
                expression: Box::new(literal),
                target_type: last,
                cast_kind: CastKind::Implicit,
            },
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        });
        args
    }

    pub(crate) fn infer_method_call_return_type(
        &mut self,
        method_symbol: SymbolId,
        receiver_type: TypeId,
    ) -> LoweringResult<TypeId> {
        let declared_return = {
            let tt = self.context.type_table.borrow();
            self.context
                .symbol_table
                .get_symbol(method_symbol)
                .and_then(|s| tt.get(s.type_id))
                .and_then(|t| match t.kind {
                    TypeKind::Function { return_type, .. } => Some(return_type),
                    _ => None,
                })
        };
        if let Some(declared) = declared_return {
            let resolved = self.substitute_receiver_type(declared, receiver_type);
            if resolved != declared {
                return Ok(resolved);
            }
        }
        // Phase 1: Collect all necessary information with immutable borrow
        let substitution_result = {
            let type_table = self.context.type_table.borrow();

            // Get the method symbol
            let method_type_id = match self.context.symbol_table.get_symbol(method_symbol) {
                Some(symbol) if symbol.type_id.is_valid() => symbol.type_id,
                _ => {
                    // Method symbol has no type info. This happens for true
                    // built-ins (Array/String placeholders) AND for a method
                    // that a cross-module / typedef receiver bound to a TYPELESS
                    // PLACEHOLDER symbol — e.g. `bytes.sub(...)` where `bytes :
                    // haxe.io.Bytes` (a typedef for rayzor.Bytes whose phantom
                    // Class has an empty scope). Falling straight to
                    // `infer_builtin_method_type` there silently decays the
                    // return type to Dynamic (no Bytes arm), and a later
                    // `.toString()` on that Dynamic mis-dispatches to an
                    // arbitrary concrete class. So FIRST recover the real
                    // DECLARED method from the receiver class via
                    // `resolve_class_method_symbol` (which already handles the
                    // typedef / phantom-class case and only returns a
                    // valid-typed symbol) and use its declared return type.
                    drop(type_table);
                    let method_name_intern = self
                        .context
                        .symbol_table
                        .get_symbol(method_symbol)
                        .map(|s| s.name);
                    let recv_class_symbol = {
                        let tt = self.context.type_table.borrow();
                        let mut cur = receiver_type;
                        let mut found = None;
                        for _ in 0..8 {
                            match tt.get(cur).map(|ti| &ti.kind) {
                                Some(crate::tast::core::TypeKind::Class { symbol_id, .. }) => {
                                    found = Some(*symbol_id);
                                    break;
                                }
                                Some(crate::tast::core::TypeKind::TypeAlias {
                                    target_type,
                                    ..
                                }) => cur = *target_type,
                                Some(crate::tast::core::TypeKind::GenericInstance {
                                    base_type,
                                    ..
                                }) => cur = *base_type,
                                // `Null<C>.method()` — the declaring class is C.
                                Some(crate::tast::core::TypeKind::Optional {
                                    inner_type, ..
                                }) => cur = *inner_type,
                                _ => break,
                            }
                        }
                        found
                    };
                    if let (Some(mn), Some(cs)) = (method_name_intern, recv_class_symbol) {
                        if let Some(real_method) = self.resolve_class_method_symbol(cs, mn) {
                            let real_valid = real_method != method_symbol
                                && self
                                    .context
                                    .symbol_table
                                    .get_symbol(real_method)
                                    .map_or(false, |s| s.type_id.is_valid());
                            if real_valid {
                                return self
                                    .infer_method_call_return_type(real_method, receiver_type);
                            }
                        }
                        // No typed declaration symbol exists anywhere yet (the
                        // receiver class's file TAST-lowers later). Recover the
                        // DECLARED signature from the parsed AST via the sig
                        // index and type this symbol from it, so the call's
                        // return doesn't decay to Dynamic (whose later member
                        // dispatch guesses among same-named methods).
                        if let Some(mut sig) = self.resolve_declared_method_sig(cs, mn, false) {
                            if sig.return_type.is_none() && sig.type_params.is_empty() {
                                sig.return_type = self.inherited_method_return(cs, mn);
                            }
                            let fn_ty = self.apply_declared_sig(method_symbol, &sig);
                            let ret = {
                                let tt = self.context.type_table.borrow();
                                match tt.get(fn_ty).map(|i| &i.kind) {
                                    Some(crate::tast::core::TypeKind::Function {
                                        return_type,
                                        ..
                                    }) => Some(*return_type),
                                    _ => None,
                                }
                            };
                            if let Some(ret) = ret {
                                return Ok(ret);
                            }
                        }
                    }
                    if let Some(mn) = method_name_intern {
                        if let Some(ret) = self.structural_method_return_type(receiver_type, mn) {
                            return Ok(ret);
                        }
                        // `k.hashCode()` with `K:{function hashCode():Int;}`:
                        // the constraint's structure declares the method.
                        let constraints = match self
                            .context
                            .type_table
                            .borrow()
                            .get(receiver_type)
                            .map(|t| &t.kind)
                        {
                            Some(TypeKind::TypeParameter { constraints, .. }) => {
                                constraints.clone()
                            }
                            _ => Vec::new(),
                        };
                        if let Some(ret) = constraints
                            .iter()
                            .find_map(|&c| self.structural_method_return_type(c, mn))
                        {
                            return Ok(ret);
                        }
                        // `v.twice()` with `T:IV`: the interface declares it.
                        for &constraint in &constraints {
                            let iface = self.resolve_type_to_class_symbol(constraint).filter(|s| {
                                self.context.symbol_table.get_symbol(*s).is_some_and(|sym| {
                                    sym.kind == crate::tast::symbols::SymbolKind::Interface
                                })
                            });
                            if let Some(method) =
                                iface.and_then(|i| self.resolve_class_method_symbol(i, mn))
                            {
                                return self.infer_method_call_return_type(method, constraint);
                            }
                        }
                    }

                    // Use infer_builtin_method_type to get the method's function type,
                    // then extract the return type from it.
                    let method_func_type =
                        self.infer_builtin_method_type(receiver_type, method_symbol)?;
                    let type_table = self.context.type_table.borrow();
                    return match type_table.get(method_func_type) {
                        Some(info) => match &info.kind {
                            crate::tast::core::TypeKind::Function { return_type, .. } => {
                                Ok(*return_type)
                            }
                            _ => Ok(method_func_type), // Not a function type — it's the type itself (e.g., length: Int)
                        },
                        None => Ok(type_table.dynamic_type()),
                    };
                }
            };

            // Get the method's function type
            let return_type = match type_table.get(method_type_id) {
                Some(method_type) => match &method_type.kind {
                    crate::tast::core::TypeKind::Function { return_type, .. } => *return_type,
                    _ => return Ok(type_table.dynamic_type()),
                },
                None => return Ok(type_table.dynamic_type()),
            };

            // Compute the substitution
            let sub_result =
                self.compute_type_substitution(return_type, receiver_type, &type_table);
            if matches!(sub_result, TypeSubstitutionResult::NoChange(_)) {
                if let Some(rt_info) = type_table.get(return_type) {
                    if let crate::tast::core::TypeKind::TypeParameter {
                        symbol_id: ret_sym, ..
                    } = &rt_info.kind
                    {
                        if let Some(recv_info) = type_table.get(receiver_type) {
                            if let crate::tast::core::TypeKind::GenericInstance {
                                base_type,
                                type_args: recv_type_args,
                                ..
                            } = &recv_info.kind
                            {
                                if let Some(base_info) = type_table.get(*base_type) {
                                    if let crate::tast::core::TypeKind::Class {
                                        type_args: base_params,
                                        ..
                                    } = &base_info.kind
                                    {}
                                }
                            }
                        }
                    }
                }
            }
            sub_result
        };

        // Phase 2: Create new type if needed (with mutable borrow)
        match substitution_result {
            TypeSubstitutionResult::NoChange(type_id) => Ok(type_id),
            TypeSubstitutionResult::DirectSubstitution(type_id) => Ok(type_id),
            TypeSubstitutionResult::NeedGenericInstance {
                base_type,
                type_args,
            } => Ok(self
                .context
                .type_table
                .borrow_mut()
                .create_generic_instance(base_type, type_args)),
            TypeSubstitutionResult::NeedClassInstance {
                symbol_id,
                type_args,
            } => Ok(self
                .context
                .type_table
                .borrow_mut()
                .create_class_type(symbol_id, type_args)),
            TypeSubstitutionResult::NeedOptional { inner_type } => Ok(self
                .context
                .type_table
                .borrow_mut()
                .create_optional_type(inner_type)),
            TypeSubstitutionResult::NeedArray { element_type } => Ok(self
                .context
                .type_table
                .borrow_mut()
                .create_array_type(element_type)),
            TypeSubstitutionResult::NeedTypeAlias {
                symbol_id,
                target_type,
                type_args,
            } => Ok(self.context.type_table.borrow_mut().create_type(
                crate::tast::core::TypeKind::TypeAlias {
                    symbol_id,
                    target_type,
                    type_args,
                },
            )),
        }
    }

    /// Follow constructor forwarding while binding each abstract's own parameters.
    pub(crate) fn forwarded_constructor_type(&self, class_type: TypeId) -> Option<TypeId> {
        let index = self.static_sig_index.as_ref()?.clone();
        let mut current = class_type;
        let mut forwarded = false;
        let mut seen = std::collections::BTreeSet::new();
        loop {
            if !seen.insert(current) {
                return None;
            }
            let (symbol, underlying, arguments) = {
                let table = self.context.type_table.borrow();
                match table.get(current).map(|ty| &ty.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => {
                        current = *target_type;
                        continue;
                    }
                    Some(TypeKind::Abstract {
                        symbol_id,
                        underlying,
                        type_args,
                    }) => (*symbol_id, *underlying, type_args.clone()),
                    Some(TypeKind::Class {
                        symbol_id,
                        type_args,
                    }) => (*symbol_id, None, type_args.clone()),
                    _ => break,
                }
            };
            let declaration = self.context.symbol_table.get_symbol(symbol)?;
            if declaration.kind != SymbolKind::Abstract {
                break;
            }
            let name = self
                .context
                .string_interner
                .get(declaration.qualified_name.unwrap_or(declaration.name))?;
            let Some(parameters) = index.borrow_mut().forwarding_constructor_params(name) else {
                break;
            };
            let underlying = underlying.or_else(|| {
                self.context
                    .type_table
                    .borrow()
                    .resolve_abstract_underlying(symbol)
            })?;
            let mut mentioned = std::collections::BTreeSet::new();
            self.collect_type_param_symbols(underlying, 0, &mut mentioned);
            let bindings = mentioned
                .into_iter()
                .filter_map(|symbol| {
                    let name = self.context.symbol_table.get_symbol(symbol)?.name;
                    let name = self.context.string_interner.get(name)?;
                    let position = parameters.iter().position(|parameter| parameter == name)?;
                    Some((symbol, *arguments.get(position)?))
                })
                .collect::<Vec<_>>();
            current = self.substitute_type_bindings(underlying, &bindings, false);
            forwarded = true;
        }
        forwarded.then_some(current)
    }

    /// The parameter types of a class's constructor, as `class_type` instantiates them.
    pub(crate) fn constructor_param_types(&mut self, class_type: TypeId) -> Option<Vec<TypeId>> {
        // A class without a constructor of its own takes its nearest ancestor's,
        // written over that ancestor's type parameters: each `extends Base<Props>`
        // on the way binds them.
        let mut supertypes = Vec::new();
        let mut current = self.resolve_type_to_class_symbol(class_type);
        while let Some(class) = current {
            let Some(superclass) = self
                .context
                .symbol_table
                .get_class_hierarchy(class)
                .and_then(|h| h.superclass)
            else {
                break;
            };
            if supertypes.len() > 16 || supertypes.contains(&superclass) {
                break;
            }
            supertypes.push(superclass);
            current = self.resolve_type_to_class_symbol(superclass);
        }
        let params = match self.constructor_declared_param_types(class_type) {
            Some(params) => params,
            None => supertypes
                .clone()
                .into_iter()
                .find_map(|superclass| self.constructor_declared_param_types(superclass))?,
        };
        Some(
            params
                .into_iter()
                .map(|param| {
                    let param = self.substitute_receiver_type(param, class_type);
                    supertypes.iter().fold(param, |param, &superclass| {
                        self.substitute_receiver_type(param, superclass)
                    })
                })
                .collect(),
        )
    }

    /// The declared parameter types of a class's constructor.
    pub(crate) fn constructor_declared_param_types(
        &mut self,
        class_type: TypeId,
    ) -> Option<Vec<TypeId>> {
        let class_symbol = self.resolve_type_to_class_symbol(class_type)?;
        let ctor = self
            .class_constructor_symbols
            .get(&class_symbol)
            .copied()
            .or_else(|| {
                self.context
                    .symbol_table
                    .get_class_constructor(class_symbol)
            })
            .or_else(|| {
                // An abstract's constructor lives in the abstract's own scope.
                let sym = self.context.symbol_table.get_symbol(class_symbol)?;
                if sym.kind != crate::tast::symbols::SymbolKind::Abstract {
                    return None;
                }
                let new_name = self.context.string_interner.intern("new");
                self.context
                    .symbol_table
                    .lookup_symbol(sym.scope_id, new_name)
                    .filter(|s| s.kind == crate::tast::symbols::SymbolKind::Function)
                    .map(|s| s.id)
            });
        let params = if let Some(ctor) = ctor {
            self.function_param_types_from_symbol(ctor)?
        } else {
            let new_name = self.context.intern_string("new");
            let sig = self.resolve_declared_method_sig(class_symbol, new_name, false)?;
            let type_params = self
                .context
                .symbol_table
                .get_class_type_params(class_symbol)
                .into_iter()
                .flatten()
                .filter_map(|ty| {
                    let table = self.context.type_table.borrow();
                    let TypeKind::TypeParameter { symbol_id, .. } = &table.get(*ty)?.kind else {
                        return None;
                    };
                    Some((self.context.symbol_table.get_symbol(*symbol_id)?.name, *ty))
                })
                .collect::<BTreeMap<_, _>>();
            let has_type_params = !type_params.is_empty();
            if has_type_params {
                self.context.push_type_parameters(type_params);
            }
            let dynamic = self.context.type_table.borrow().dynamic_type();
            let params = sig
                .params
                .iter()
                .map(|hint| {
                    hint.as_ref()
                        .and_then(|hint| self.lower_type(hint).ok())
                        .unwrap_or(dynamic)
                })
                .collect::<Vec<_>>();
            if has_type_params {
                self.context.pop_type_parameters();
            }
            params
        };
        Some(params)
    }

    /// The type an enclosing declaration or assignment expects a `new` to
    /// build. A nullable class value is built as the class itself.
    pub(crate) fn new_type_hint(&self) -> Option<TypeId> {
        let hint = self.context.expected_new_type_hint?;
        let table = self.context.type_table.borrow();
        match table.get(hint).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => Some(*inner_type),
            _ => Some(hint),
        }
    }

    /// Which parameters a constructor declares optional (`?x`, or with a default).
    pub(crate) fn constructor_optional_flags(&mut self, class_type: TypeId) -> Vec<bool> {
        let Some(class_symbol) = self.resolve_type_to_class_symbol(class_type) else {
            return Vec::new();
        };
        let ctor = self
            .class_constructor_symbols
            .get(&class_symbol)
            .copied()
            .or_else(|| {
                self.context
                    .symbol_table
                    .get_class_constructor(class_symbol)
            });
        if let Some(ctor) = ctor {
            let Some(symbol) = self.context.symbol_table.get_symbol(ctor) else {
                return Vec::new();
            };
            let table = self.context.type_table.borrow();
            return match table.get(symbol.type_id).map(|t| &t.kind) {
                Some(TypeKind::Function { labels, .. }) => {
                    labels.iter().map(|label| label.optional).collect()
                }
                _ => Vec::new(),
            };
        }
        let new = self.context.intern_string("new");
        self.resolve_declared_method_sig(class_symbol, new, false)
            .map(|sig| sig.optional)
            .unwrap_or_default()
    }

    pub(crate) fn function_param_types_from_symbol(&self, sym_id: SymbolId) -> Option<Vec<TypeId>> {
        let sym = self.context.symbol_table.get_symbol(sym_id)?;
        let type_table = self.context.type_table.borrow();
        let t = type_table.get(sym.type_id)?;
        if let crate::tast::core::TypeKind::Function { params, .. } = &t.kind {
            Some(params.clone())
        } else {
            None
        }
    }
}
