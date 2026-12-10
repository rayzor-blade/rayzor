//! The fields of an object value. Callers see only this API: the order
//! `iter`, `keys`, `values` and `into_iter` yield is the one place field order
//! is defined, and equality ignores order.

use super::value::MacroValue;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObjectFields(BTreeMap<String, MacroValue>);

impl ObjectFields {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&MacroValue> {
        self.0.get(name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut MacroValue> {
        self.0.get_mut(name)
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Sets a field, which keeps its place when it is already there.
    pub fn insert(&mut self, name: String, value: MacroValue) -> Option<MacroValue> {
        self.0.insert(name, value)
    }

    pub fn remove(&mut self, name: &str) -> Option<MacroValue> {
        self.0.remove(name)
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&String, &MacroValue)> {
        self.0.iter()
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &String> {
        self.0.keys()
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = &MacroValue> {
        self.0.values()
    }
}

impl IntoIterator for ObjectFields {
    type Item = (String, MacroValue);
    type IntoIter = std::collections::btree_map::IntoIter<String, MacroValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a ObjectFields {
    type Item = (&'a String, &'a MacroValue);
    type IntoIter = std::collections::btree_map::Iter<'a, String, MacroValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl FromIterator<(String, MacroValue)> for ObjectFields {
    fn from_iter<I: IntoIterator<Item = (String, MacroValue)>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl Extend<(String, MacroValue)> for ObjectFields {
    fn extend<I: IntoIterator<Item = (String, MacroValue)>>(&mut self, iter: I) {
        self.0.extend(iter);
    }
}

impl<const N: usize> From<[(String, MacroValue); N]> for ObjectFields {
    fn from(fields: [(String, MacroValue); N]) -> Self {
        fields.into_iter().collect()
    }
}
