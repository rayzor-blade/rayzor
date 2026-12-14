//! What the bytecode VM asks of the interpreter: its own functions, on values.

use super::*;
use crate::macro_system::bytecode::Iter;
use crate::macro_system::environment::VariableBinding;

impl MacroInterpreter {
    /// `receiver.method(args)` where the receiver reads null: an `inline` method
    /// of the receiver's declared class runs on it, as the inlined body would.
    pub(crate) fn vm_inline_on_null(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        self.call_inline_on_null(receiver, method, args, location)
    }

    /// `receiver.method(args)`. An abstract method that reassigns `this` also
    /// returns the new receiver.
    pub(crate) fn vm_method(
        &mut self,
        receiver: &MacroValue,
        method: &str,
        args: Vec<MacroValue>,
        site: (usize, u32),
        location: SourceLocation,
    ) -> Result<(MacroValue, Option<MacroValue>), MacroError> {
        if let MacroValue::Object(_) = receiver {
            if let Some(call) = self.object_calls.get(&site)
                && call.method.fits(args.len())
                && is_class_of(Some(receiver), Some(&call.class))
                && has_no_field(Some(receiver), method)
            {
                let method = Arc::clone(&call.method);
                let cell = Arc::new(std::sync::Mutex::new(receiver.clone()));
                let result = self.call_prepared(&method, args, Some(&cell), location);
                self.updated_this = None;
                return result.map(|value| (value, None));
            }
            return self.resolve_method(receiver, method, args, site, location);
        }
        if let Some(result) = receiver.mutate_map(method, &args) {
            return Ok((result, None));
        }
        self.updated_this = None;
        let result = self.method_call(receiver, method, args, location)?;
        let updated = self
            .updated_this
            .take()
            .filter(|_| matches!(receiver, MacroValue::Abstract(..)));
        Ok((result, updated))
    }

    /// `vm_method` on an object that has no remembered target: resolved in
    /// full, and remembered when it reached a method of its class.
    #[inline(never)]
    fn resolve_method(
        &mut self,
        receiver: &MacroValue,
        method: &str,
        args: Vec<MacroValue>,
        site: (usize, u32),
        location: SourceLocation,
    ) -> Result<(MacroValue, Option<MacroValue>), MacroError> {
        if let Some(result) = receiver.mutate_map(method, &args) {
            return Ok((result, None));
        }
        let target = Arc::new(std::sync::Mutex::new(None));
        self.record = Some(Record {
            name: method.to_string(),
            depth: self.call_depth,
            target: Arc::clone(&target),
        });
        self.updated_this = None;
        let result = self.method_call(receiver, method, args, location);
        self.record = None;
        self.updated_this = None;
        let reached = target.lock().expect("call record lock poisoned").take();
        if let Some((prepared, true)) = reached
            && let MacroValue::Object(object) = receiver
            && method != "toString"
            && !object.with(|fields| fields.contains_key("expr"))
            && let Some(class) = class_of_plain(Some(receiver))
            && !HOST_TYPES.contains(&&*class)
        {
            self.object_calls.insert(
                site,
                ObjectCall {
                    class,
                    method: prepared,
                },
            );
        }
        result.map(|value| (value, None))
    }

    /// Match `value` against `pattern` with the interpreter's matcher. Returns
    /// the value of each of `names`, or `None` when the pattern does not match.
    /// A pattern that binds other names than the compiler declared is an error.
    pub(crate) fn vm_match(
        &mut self,
        value: &MacroValue,
        pattern: &parser::Pattern,
        names: &[(String, u16)],
        location: SourceLocation,
    ) -> Result<Option<Vec<MacroValue>>, MacroError> {
        self.env.push_scope();
        let matched = self.match_pattern(value, pattern);
        let bound = self.env.take_scope();
        if !matched? {
            return Ok(None);
        }
        let mut values = Vec::with_capacity(names.len());
        for (name, _) in names {
            match bound.iter().find(|(held, _)| held == name) {
                Some((_, value)) => values.push(value.clone()),
                None => return Err(Self::pattern_binding_error(name, location)),
            }
        }
        if let Some((name, _)) = bound
            .iter()
            .find(|(held, _)| !names.iter().any(|(name, _)| name == held))
        {
            return Err(Self::pattern_binding_error(name, location));
        }
        Ok(Some(values))
    }

    fn pattern_binding_error(name: &str, location: SourceLocation) -> MacroError {
        MacroError::RuntimeError {
            message: format!("pattern variable `{name}` is not a capture in this switch"),
            location,
        }
    }

    /// Evaluate `expr` with the locals of `scope` defined in the environment,
    /// and store their values back afterwards. The definitions stay until the
    /// function's frame is closed, which names declared by `expr` rely on.
    pub(crate) fn vm_eval_scoped(
        &mut self,
        expr: &Expr,
        scope: &crate::macro_system::bytecode::Scope,
        stack: &mut [MacroValue],
        cells: &[Option<VariableBinding>],
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        if scope.retains
            && let Some(local) = scope.locals.iter().find(|local| {
                local.receiver
                    && !local.boxed
                    && matches!(stack[local.slot as usize], MacroValue::Abstract(..))
            })
        {
            return Err(MacroError::RuntimeError {
                message: format!(
                    "a function keeps abstract value `{}`, which the bytecode VM cannot share with it",
                    local.name
                ),
                location,
            });
        }
        for local in &scope.locals {
            if local.boxed {
                if let Some(cell) = &cells[local.slot as usize] {
                    self.env.define_binding(&local.name, Arc::clone(cell));
                }
            } else {
                self.env
                    .define(&local.name, stack[local.slot as usize].clone());
            }
        }
        let result = self.eval_expr(expr)?;
        for local in scope.locals.iter().filter(|local| !local.boxed) {
            if let Some(value) = self.env.get(&local.name) {
                stack[local.slot as usize] = value;
            }
        }
        Ok(result)
    }

    /// The call `callee(args)`, made from compiled code, where `this` is the
    /// caller's. A bare name that reached a sibling method before goes
    /// straight to it, while the class, the imports, the class of `this` and
    /// the names in scope are the same; any other call, and the first one at a
    /// site, is resolved in full.
    pub(crate) fn vm_call_host(
        &mut self,
        callee: &Arc<Expr>,
        args: Vec<MacroValue>,
        this: Option<&MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let ExprKind::Ident(name) = &callee.kind else {
            return self.call_resolved(callee, None, args, location);
        };
        let site = Arc::as_ptr(callee) as usize;
        if let Some(call) = self.sibling_calls.get(&site)
            && self
                .macro_class_stack
                .last()
                .is_some_and(|top| Arc::ptr_eq(top, &call.owner) || top == &call.owner)
            && Arc::ptr_eq(&self.import_map, &call.imports)
            && call.method.fits(args.len())
            && is_class_of(this, call.this_class.as_ref())
            && (!call.instance || has_no_field(this, name))
            && (!self.env.has_variables()
                || (!self.env.contains(name)
                    && (call.this_class.is_some() || !self.env.contains("this"))))
        {
            let method = Arc::clone(&call.method);
            let instance = call.instance;
            let same_scope = call.same_class
                && self.source_file.as_ref().is_some_and(|source| {
                    method
                        .class
                        .as_ref()
                        .is_some_and(|class| Arc::ptr_eq(source, &class.source_file))
                });
            let cell = match this {
                Some(this) if instance => Some(Arc::new(std::sync::Mutex::new(this.clone()))),
                _ => None,
            };
            let result = self.call_prepared_in(&method, args, cell.as_ref(), location, same_scope);
            self.updated_this = None;
            return result;
        }
        self.resolve_call(callee, name, site, args, this, location)
    }

    /// `vm_call_host` for a call that has no remembered target: resolved in
    /// full, and remembered when it reached a sibling method.
    #[inline(never)]
    fn resolve_call(
        &mut self,
        callee: &Arc<Expr>,
        name: &str,
        site: usize,
        args: Vec<MacroValue>,
        this: Option<&MacroValue>,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let target = Arc::new(std::sync::Mutex::new(None));
        self.record = Some(Record {
            name: name.to_string(),
            depth: self.call_depth,
            target: Arc::clone(&target),
        });
        let result = self.call_resolved(callee, None, args, location);
        self.record = None;
        let reached = target.lock().expect("call record lock poisoned").take();
        let this_class = class_of_plain(this);
        if let Some((method, instance)) = reached
            && (this_class.is_some() || (this.is_none() && !instance && !self.env.contains("this")))
            && self.import_map.get(WILDCARD_OWNERS_KEY).is_none()
            && let Some(owner) = self.macro_class_stack.last()
        {
            self.sibling_calls.insert(
                site,
                SiblingCall {
                    _site: Arc::clone(callee),
                    same_class: method.class.as_ref().is_some_and(|class| {
                        Arc::ptr_eq(&class.owner, owner)
                            && Arc::ptr_eq(&class.imports, &self.import_map)
                    }),
                    method,
                    instance,
                    this_class,
                    owner: Arc::clone(owner),
                    imports: Arc::clone(&self.import_map),
                },
            );
        }
        result
    }

    /// Assigns the receiver a method returned to the place `expr` assigns to.
    pub(crate) fn vm_write_back(
        &mut self,
        expr: &Expr,
        scope: &crate::macro_system::bytecode::Scope,
        stack: &mut [MacroValue],
        cells: &[Option<VariableBinding>],
        updated: MacroValue,
        location: SourceLocation,
    ) -> Result<(), MacroError> {
        self.env
            .define(crate::macro_system::bytecode::UPDATED, updated);
        self.vm_eval_scoped(expr, scope, stack, cells, location)
            .map(|_| ())
    }

    /// `base.field = value` for a local that holds anything but an object: a
    /// reified expression yields a new value, which replaces the local and
    /// every alias of the old one.
    pub(crate) fn vm_set_field(
        &mut self,
        base: &mut MacroValue,
        field: &str,
        value: MacroValue,
        location: SourceLocation,
    ) -> Result<(), MacroError> {
        let old = base.clone();
        let mut new = old.clone();
        if !new.set_field(field, value) {
            return Err(MacroError::TypeError {
                message: format!("cannot assign field '{field}' on {}", old.type_name()),
                location,
            });
        }
        self.replace_references(&old, &new);
        *base = new;
        Ok(())
    }

    /// `target = value` for the bare name `target`, which is not a local.
    pub(crate) fn vm_assign_name(
        &mut self,
        target: &Expr,
        value: MacroValue,
        location: SourceLocation,
    ) -> Result<(), MacroError> {
        self.assign_place(target, value, location).map(|_| ())
    }

    /// `left == name`: the bare `name` as a constructor of the enum `left` is of.
    pub(crate) fn vm_hinted_constructor(
        &self,
        left: &MacroValue,
        name: &str,
    ) -> Option<MacroValue> {
        self.hinted_named(left, name)
    }

    /// Whether an import in scope names a type like a basic one.
    pub(crate) fn vm_primitives_shadowed(&mut self) -> bool {
        self.primitives_shadowed()
    }

    pub(crate) fn vm_index(
        &mut self,
        base: &MacroValue,
        index: &MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.index_access(base, index, location)
    }

    pub(crate) fn vm_unary(
        &self,
        op: &UnaryOp,
        value: &MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.apply_unary_op(op, value, location)
    }

    /// `current op= right`, which skips the abstract operators of `current op right`.
    pub(crate) fn vm_compound(
        &mut self,
        op: BinaryOp,
        current: MacroValue,
        right: MacroValue,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        let (current, right) = if op == BinaryOp::Add {
            (self.type_as_text(current), self.type_as_text(right))
        } else {
            (current, right)
        };
        ast_bridge::apply_binary_op(&op, &current, &right, location)
    }

    pub(crate) fn vm_coerce(
        &mut self,
        value: MacroValue,
        ty: &parser::Type,
        location: SourceLocation,
    ) -> Result<MacroValue, MacroError> {
        self.coerce_value(value, Some(ty), location)
    }

    /// Start iterating `value` the way a `for` loop does.
    pub(crate) fn vm_iter_start(
        &mut self,
        value: MacroValue,
        location: SourceLocation,
    ) -> Result<Iter, MacroError> {
        let mut value = value;
        loop {
            if self.has_method(&value, "hasNext") && self.has_method(&value, "next") {
                if let MacroValue::Object(object) = &value
                    && object.is_unique()
                {
                    let fields = object.read();
                    if fields.get("__type__").and_then(MacroValue::as_string) == Some("IntIterator")
                    {
                        let min = fields.get("min").and_then(MacroValue::as_int).unwrap_or(0);
                        let max = fields.get("max").and_then(MacroValue::as_int).unwrap_or(0);
                        return Ok(Iter::Range {
                            next: min,
                            end: max,
                        });
                    }
                }
                return Ok(Iter::Protocol(value));
            }
            if self.has_method(&value, "iterator") {
                let iterator = self.method_call(&value, "iterator", Vec::new(), location)?;
                if !matches!(iterator, MacroValue::Array(_) | MacroValue::Map(_))
                    && !(self.has_method(&iterator, "hasNext")
                        && self.has_method(&iterator, "next"))
                {
                    return Err(MacroError::TypeError {
                        message: "iterator() must return an object with hasNext() and next()"
                            .into(),
                        location,
                    });
                }
                value = iterator;
                continue;
            }
            if let MacroValue::Array(array) = value.underlying() {
                return Ok(Iter::Array {
                    array: array.clone(),
                    index: 0,
                });
            }
            return Ok(Iter::Items(
                self.get_iterable(&value, location)?.into_iter(),
            ));
        }
    }

    /// The next item of a `hasNext`/`next` object, if it has one.
    pub(crate) fn vm_protocol_next(
        &mut self,
        receiver: &MacroValue,
        location: SourceLocation,
    ) -> Result<Option<MacroValue>, MacroError> {
        if !self
            .method_call(receiver, "hasNext", Vec::new(), location)?
            .is_truthy()
        {
            return Ok(None);
        }
        self.method_call(receiver, "next", Vec::new(), location)
            .map(Some)
    }

    pub(crate) fn source_file_name(&self) -> Option<&str> {
        self.source_file.as_deref()
    }

    /// Whether `name` resolves to the class of that name, so the standard one.
    pub(crate) fn vm_class_is_itself(&self, name: &str) -> bool {
        self.resolve_class_name(name) == name
    }

    pub(crate) fn vm_string_length(&self, text: &Arc<str>) -> i64 {
        self.characters.len(text) as i64
    }

    /// `text.charAt(index)`
    pub(crate) fn vm_char_at(&self, text: &Arc<str>, index: &MacroValue) -> MacroValue {
        let index = index.as_int().unwrap_or(0) as usize;
        MacroValue::String(match self.characters.at(text, index) {
            Some(c) if c.is_ascii() => ascii_string(c),
            Some(c) => Arc::from(c.to_string().as_str()),
            None => Arc::from(""),
        })
    }

    /// `text.charCodeAt(index)`
    pub(crate) fn vm_char_code_at(&self, text: &Arc<str>, index: &MacroValue) -> MacroValue {
        let index = index.as_int().unwrap_or(0);
        usize::try_from(index)
            .ok()
            .and_then(|index| self.characters.at(text, index))
            .map_or(MacroValue::Null, |character| {
                MacroValue::Int(character as i64)
            })
    }
}

/// Classes whose instances the macro runtime implements itself, ahead of any
/// method their source declares.
const HOST_TYPES: [&str; 13] = [
    "Date",
    "haxe.io.Bytes",
    "sys.io.FileInput",
    "sys.io.FileOutput",
    "sys.io.Stdout",
    "sys.io.Stderr",
    "EReg",
    "StringBuf",
    "sys.io.ProcessOutput",
    "sys.io.ProcessStdout",
    "sys.io.Process",
    "haxe.iterators.ArrayIterator",
    "IntIterator",
];

/// The class name of `this` when it is an instance of a class that holds no
/// entries the macro runtime keeps for itself besides the class.
fn class_of_plain(this: Option<&MacroValue>) -> Option<Arc<str>> {
    let MacroValue::Object(object) = this? else {
        return None;
    };
    object.with(|fields| {
        let MacroValue::String(class) = fields.class_of()? else {
            return None;
        };
        let plain = fields
            .keys()
            .all(|key| key == "__type__" || !ObjectFields::is_internal(key));
        plain.then(|| Arc::clone(class))
    })
}

/// Whether `value` is no object with a field named `name`, which a call of
/// that name reaches before any method.
fn has_no_field(value: Option<&MacroValue>, name: &str) -> bool {
    match value {
        Some(MacroValue::Object(object)) => !object.with(|fields| fields.contains_key(name)),
        _ => true,
    }
}

/// Whether `this` is an instance of the class `wanted`, or has none when
/// `wanted` is None.
fn is_class_of(this: Option<&MacroValue>, wanted: Option<&Arc<str>>) -> bool {
    match (this, wanted) {
        (Some(MacroValue::Object(object)), Some(wanted)) => object.with(|fields| {
            matches!(fields.class_of(), Some(MacroValue::String(class))
                if Arc::ptr_eq(class, wanted) || **class == **wanted)
        }),
        (_, None) => true,
        _ => false,
    }
}
