//! What the bytecode VM asks of the interpreter: its own functions, on values.

use super::*;
use crate::macro_system::bytecode::Iter;

impl MacroInterpreter {
    /// `receiver.method(args)`. An abstract method that reassigns `this` also
    /// returns the new receiver.
    pub(crate) fn vm_method(
        &mut self,
        receiver: &MacroValue,
        method: &str,
        args: Vec<MacroValue>,
        location: SourceLocation,
    ) -> Result<(MacroValue, Option<MacroValue>), MacroError> {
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
