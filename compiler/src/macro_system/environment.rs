use super::value::{MacroValue, ObjectFields};
use smallvec::{SmallVec, smallvec};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub type VariableBinding = Arc<Mutex<MacroValue>>;

/// Scoped variable environment for the macro interpreter.
///
/// Implements lexical scoping with nested scope frames. Variables
/// are looked up from innermost to outermost scope.
#[derive(Debug, Clone)]
pub struct Environment {
    /// Every variable of every open scope, outermost scope first.
    vars: Vec<(String, VariableBinding)>,
    /// Where each open scope starts in `vars`; the first is the global scope.
    scopes: SmallVec<[usize; 8]>,
}

impl Environment {
    /// Create a new environment with a single global scope
    pub fn new() -> Self {
        Self {
            vars: Vec::new(),
            scopes: smallvec![0],
        }
    }

    /// Push a new scope onto the stack (e.g., entering a block or function)
    pub fn push_scope(&mut self) {
        self.scopes.push(self.vars.len());
    }

    /// Pop the innermost scope (e.g., leaving a block or function)
    ///
    /// Returns false when only the global scope remains.
    pub fn pop_scope(&mut self) -> bool {
        if self.scopes.len() > 1 {
            let start = self.scopes.pop().unwrap_or_default();
            self.vars.truncate(start);
            true
        } else {
            false
        }
    }

    /// Close the innermost scope and return what it defined.
    pub(crate) fn take_scope(&mut self) -> Vec<(String, MacroValue)> {
        if self.scopes.len() <= 1 {
            return Vec::new();
        }
        let start = self.scopes.pop().unwrap_or_default();
        self.vars
            .drain(start..)
            .map(|(name, binding)| {
                let value = binding
                    .lock()
                    .expect("macro variable lock poisoned")
                    .clone();
                (name, value)
            })
            .collect()
    }

    fn binding(&self, name: &str) -> Option<&VariableBinding> {
        self.vars
            .iter()
            .rev()
            .find_map(|(held, binding)| (held == name).then_some(binding))
    }

    /// Look up a variable by name, searching from innermost to outermost scope
    pub fn get(&self, name: &str) -> Option<MacroValue> {
        self.binding(name)
            .map(|value| value.lock().expect("macro variable lock poisoned").clone())
    }

    /// Set an existing variable's value.
    ///
    /// Searches from innermost to outermost scope, updating the first
    /// occurrence found. Returns true if the variable was found and updated.
    pub fn set(&mut self, name: &str, value: MacroValue) -> bool {
        match self.binding(name) {
            Some(slot) => {
                if super::parallel::is_foreign(Arc::as_ptr(slot) as usize) {
                    super::parallel::abort();
                    return true;
                }
                *slot.lock().expect("macro variable lock poisoned") = value;
                true
            }
            None => false,
        }
    }

    /// Write a field of a variable's value; a reified expression's new copy
    /// replaces the old one in every alias.
    /// Returns whether the variable and field support mutation.
    pub fn mutate_object_field(&mut self, var_name: &str, field: &str, value: MacroValue) -> bool {
        let Some(old) = self.get(var_name) else {
            return false;
        };
        if self
            .binding(var_name)
            .is_some_and(|slot| super::parallel::is_foreign(Arc::as_ptr(slot) as usize))
        {
            super::parallel::abort();
            return true;
        }
        let mut new = old.clone();
        if !new.set_field(field, value) {
            return false;
        }
        if !old.same_reference(&new) {
            self.replace_references_with(&old, &new, &mut super::value::ReferenceUpdates::new());
        }
        true
    }

    pub(crate) fn replace_references_with(
        &mut self,
        old: &MacroValue,
        new: &MacroValue,
        updates: &mut super::value::ReferenceUpdates,
    ) {
        for (_, binding) in &self.vars {
            updates.replace_binding(binding, old, new);
        }
    }

    fn insert(&mut self, name: String, binding: VariableBinding) {
        let start = self.scopes.last().copied().unwrap_or_default();
        match self.vars[start..]
            .iter_mut()
            .find(|(held, _)| *held == name)
        {
            Some(slot) => slot.1 = binding,
            None => self.vars.push((name, binding)),
        }
    }

    /// Define a new variable in the current (innermost) scope.
    ///
    /// If a variable with the same name already exists in the current scope,
    /// it will be overwritten (shadowing).
    pub fn define(&mut self, name: &str, value: MacroValue) {
        self.insert(name.to_string(), Arc::new(Mutex::new(value)));
    }

    /// Define a new variable using an already-owned String key.
    ///
    /// Avoids the `&str` → `to_string()` allocation in `define()` when the caller
    /// already has an owned String (e.g., cloned param names in function calls).
    pub fn define_owned(&mut self, name: String, value: MacroValue) {
        self.insert(name, Arc::new(Mutex::new(value)));
    }

    /// Define a variable holding a copy of another thread's variable: reads
    /// see its value and an assignment ends the running speculation.
    pub fn define_foreign(&mut self, name: &str, value: MacroValue) {
        let binding = Arc::new(Mutex::new(value));
        super::parallel::mark_foreign(Arc::as_ptr(&binding) as usize);
        self.insert(name.to_string(), binding);
    }

    /// The variable each visible name stands for, innermost first.
    pub(crate) fn visible_bindings(&self) -> Vec<(String, VariableBinding)> {
        let mut seen = std::collections::HashSet::new();
        let mut visible = Vec::new();
        for (name, binding) in self.vars.iter().rev() {
            if seen.insert(name.as_str()) {
                visible.push((name.clone(), Arc::clone(binding)));
            }
        }
        visible.reverse();
        visible
    }

    /// Install the same lexical variable cell when entering a closure.
    pub fn define_binding(&mut self, name: &str, binding: VariableBinding) {
        self.insert(name.to_string(), binding);
    }

    /// Whether any variable is defined in any scope.
    pub fn has_variables(&self) -> bool {
        !self.vars.is_empty()
    }

    /// Check if a variable exists in any scope
    pub fn contains(&self, name: &str) -> bool {
        self.binding(name).is_some()
    }

    /// Get the current scope depth (0 = global only)
    pub fn depth(&self) -> usize {
        self.scopes.len() - 1
    }

    /// Get all variable names visible in the current scope (for debugging/error messages)
    pub fn visible_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.vars.iter().map(|(name, _)| name.as_str()).collect();
        names.sort();
        names.dedup();
        names
    }

    /// Create a snapshot of all variables (for closures)
    pub fn capture_all(&self) -> BTreeMap<String, MacroValue> {
        let mut captured = BTreeMap::new();
        // From outermost to innermost so inner scopes shadow outer
        for (name, value) in &self.vars {
            captured.insert(
                name.clone(),
                value.lock().expect("macro variable lock poisoned").clone(),
            );
        }
        captured
    }

    /// Selectively capture only the specified variables (for closures)
    ///
    /// Retains shared cells so assignments remain visible after the declaring scope exits.
    pub fn capture_used(
        &self,
        used_names: &std::collections::BTreeSet<String>,
    ) -> BTreeMap<String, VariableBinding> {
        self.capture_used_with(used_names, false)
    }

    /// `capture_used`, and `this` as well when `receiver` says so.
    pub fn capture_used_with(
        &self,
        used_names: &std::collections::BTreeSet<String>,
        receiver: bool,
    ) -> BTreeMap<String, VariableBinding> {
        let mut captured = BTreeMap::new();
        // From outermost to innermost so inner scopes shadow outer
        for (name, value) in &self.vars {
            if used_names.contains(name) || (receiver && name == "this") {
                captured.insert(name.clone(), value.clone());
            }
        }
        captured
    }
}

impl Default for Environment {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_writes_are_seen_through_every_alias() {
        let mut env = Environment::new();
        let child = MacroValue::object(ObjectFields::from([("value".into(), MacroValue::Int(1))]));
        let parent = MacroValue::object(ObjectFields::from([("child".into(), child.clone())]));
        env.define("child", child);
        env.define("parent", parent.clone());
        env.define("fields", MacroValue::array(vec![parent]));
        assert!(env.mutate_object_field("child", "value", MacroValue::Int(2)));
        assert!(env.mutate_object_field(
            "parent",
            "name",
            MacroValue::from_string("updated".into())
        ));
        let fields = env.get("fields").unwrap().as_array().unwrap();
        let parent = fields[0].as_object().unwrap();
        assert_eq!(
            parent.get("name"),
            Some(&MacroValue::from_string("updated".into()))
        );
        assert_eq!(
            parent
                .get("child")
                .and_then(MacroValue::as_object)
                .unwrap()
                .get("value"),
            Some(&MacroValue::Int(2))
        );
    }

    #[test]
    fn expression_writes_repoint_aliases() {
        let mut env = Environment::new();
        let expr = |kind| {
            MacroValue::Expr(std::sync::Arc::new(parser::Expr {
                kind,
                span: parser::Span::new(0, 0),
            }))
        };
        let e = expr(parser::ExprKind::Null);
        env.define("e", e.clone());
        env.define("holder", MacroValue::array(vec![e]));
        let replacement =
            super::super::expr_adt::def_of(&parser::ExprKind::Bool(true), parser::Span::new(0, 0))
                .unwrap();
        assert!(env.mutate_object_field("e", "expr", replacement));
        let current = env.get("e").unwrap();
        let held = env.get("holder").unwrap().as_array().unwrap()[0].clone();
        assert!(held.same_reference(&current));
        assert!(matches!(
            current.as_expr().map(|e| &e.kind),
            Some(parser::ExprKind::Bool(true))
        ));
    }

    #[test]
    fn test_define_and_get() {
        let mut env = Environment::new();
        env.define("x", MacroValue::Int(42));
        assert_eq!(env.get("x"), Some(MacroValue::Int(42)));
        assert_eq!(env.get("y"), None);
    }

    #[test]
    fn test_scoping() {
        let mut env = Environment::new();
        env.define("x", MacroValue::Int(1));

        env.push_scope();
        env.define("x", MacroValue::Int(2)); // shadow
        env.define("y", MacroValue::Int(3));
        assert_eq!(env.get("x"), Some(MacroValue::Int(2)));
        assert_eq!(env.get("y"), Some(MacroValue::Int(3)));

        env.pop_scope();
        assert_eq!(env.get("x"), Some(MacroValue::Int(1)));
        assert_eq!(env.get("y"), None);
    }

    #[test]
    fn test_set_updates_existing() {
        let mut env = Environment::new();
        env.define("x", MacroValue::Int(1));

        env.push_scope();
        // set should update the outer scope's variable, not create a new one
        assert!(env.set("x", MacroValue::Int(99)));
        assert_eq!(env.get("x"), Some(MacroValue::Int(99)));

        env.pop_scope();
        // The outer scope's value should be updated
        assert_eq!(env.get("x"), Some(MacroValue::Int(99)));
    }

    #[test]
    fn test_set_returns_false_for_undefined() {
        let mut env = Environment::new();
        assert!(!env.set("nonexistent", MacroValue::Int(1)));
    }

    #[test]
    fn test_contains() {
        let mut env = Environment::new();
        env.define("x", MacroValue::Int(1));
        assert!(env.contains("x"));
        assert!(!env.contains("y"));
    }

    #[test]
    fn test_depth() {
        let mut env = Environment::new();
        assert_eq!(env.depth(), 0);
        env.push_scope();
        assert_eq!(env.depth(), 1);
        env.push_scope();
        assert_eq!(env.depth(), 2);
        env.pop_scope();
        assert_eq!(env.depth(), 1);
    }

    #[test]
    fn test_visible_names() {
        let mut env = Environment::new();
        env.define("b", MacroValue::Int(1));
        env.define("a", MacroValue::Int(2));
        env.push_scope();
        env.define("c", MacroValue::Int(3));

        let names = env.visible_names();
        assert_eq!(names, vec!["a", "b", "c"]);
    }

    #[test]
    fn test_capture_all() {
        let mut env = Environment::new();
        env.define("x", MacroValue::Int(1));
        env.push_scope();
        env.define("x", MacroValue::Int(2)); // shadows
        env.define("y", MacroValue::Int(3));

        let captured = env.capture_all();
        // Inner scope's x should win
        assert_eq!(captured.get("x"), Some(&MacroValue::Int(2)));
        assert_eq!(captured.get("y"), Some(&MacroValue::Int(3)));
    }

    #[test]
    fn test_cannot_pop_global_scope() {
        let mut env = Environment::new();
        assert!(!env.pop_scope());
        // Should still work after trying to pop
        env.define("x", MacroValue::Int(1));
        assert_eq!(env.get("x"), Some(MacroValue::Int(1)));
    }
}
