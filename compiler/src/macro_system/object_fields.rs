//! The fields of an object value, in insertion order. Callers see only this
//! API: the order `iter`, `keys`, `values` and `into_iter` yield is the one
//! place field order is defined. Equality ignores order.

use super::value::MacroValue;
use rustc_hash::FxHashMap;
use std::fmt;

/// Objects with more fields than this are found through a name index.
const SCAN_LIMIT: usize = 16;

#[derive(Clone, Default)]
pub struct ObjectFields {
    entries: Vec<(String, MacroValue)>,
    /// Position of each name, kept only while the object has over `SCAN_LIMIT` fields.
    index: Option<Box<FxHashMap<String, usize>>>,
}

impl ObjectFields {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn position(&self, name: &str) -> Option<usize> {
        match &self.index {
            Some(index) => index.get(name).copied(),
            None => self.entries.iter().position(|(key, _)| key == name),
        }
    }

    fn reindex(&mut self) {
        self.index = (self.entries.len() > SCAN_LIMIT).then(|| {
            Box::new(
                self.entries
                    .iter()
                    .enumerate()
                    .map(|(position, (name, _))| (name.clone(), position))
                    .collect(),
            )
        });
    }

    pub fn get(&self, name: &str) -> Option<&MacroValue> {
        self.position(name)
            .map(|position| &self.entries[position].1)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut MacroValue> {
        let position = self.position(name)?;
        Some(&mut self.entries[position].1)
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.position(name).is_some()
    }

    /// Sets a field, which keeps its place when it is already there. A new
    /// field goes last.
    pub fn insert(&mut self, name: String, value: MacroValue) -> Option<MacroValue> {
        if let Some(position) = self.position(&name) {
            return Some(std::mem::replace(&mut self.entries[position].1, value));
        }
        match &mut self.index {
            Some(index) => {
                index.insert(name.clone(), self.entries.len());
                self.entries.push((name, value));
            }
            None => {
                self.entries.push((name, value));
                if self.entries.len() > SCAN_LIMIT {
                    self.reindex();
                }
            }
        }
        None
    }

    /// Removes a field. Adding it again puts it last.
    pub fn remove(&mut self, name: &str) -> Option<MacroValue> {
        let position = self.position(name)?;
        let (_, value) = self.entries.remove(position);
        if self.index.is_some() {
            self.reindex();
        }
        Some(value)
    }

    /// Whether `name` is an entry the macro runtime keeps on an object (its
    /// class, a backing value) rather than a field the program declared. The
    /// form `__name__` is reserved for them.
    pub fn is_internal(name: &str) -> bool {
        name.len() > 4 && name.starts_with("__") && name.ends_with("__")
    }

    /// Every entry, internal ones included, for copying and comparing.
    pub fn iter(&self) -> Iter<'_> {
        Iter(self.entries.iter())
    }

    /// The fields the program declared, in order. Anything the program can list
    /// (`Reflect.fields`, printing, Json, `for`) comes through here.
    pub fn visible(&self) -> impl DoubleEndedIterator<Item = (&String, &MacroValue)> {
        self.iter().filter(|(name, _)| !Self::is_internal(name))
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &String> {
        self.entries.iter().map(|(name, _)| name)
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = &MacroValue> {
        self.entries.iter().map(|(_, value)| value)
    }
}

/// Fields in insertion order.
pub struct Iter<'a>(std::slice::Iter<'a, (String, MacroValue)>);

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a String, &'a MacroValue);

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(name, value)| (name, value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl DoubleEndedIterator for Iter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(|(name, value)| (name, value))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl PartialEq for ObjectFields {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .entries
                .iter()
                .all(|(name, value)| other.get(name) == Some(value))
    }
}

impl fmt::Debug for ObjectFields {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl IntoIterator for ObjectFields {
    type Item = (String, MacroValue);
    type IntoIter = std::vec::IntoIter<(String, MacroValue)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a> IntoIterator for &'a ObjectFields {
    type Item = (&'a String, &'a MacroValue);
    type IntoIter = Iter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl FromIterator<(String, MacroValue)> for ObjectFields {
    fn from_iter<I: IntoIterator<Item = (String, MacroValue)>>(iter: I) -> Self {
        let mut fields = Self::new();
        fields.extend(iter);
        fields
    }
}

impl Extend<(String, MacroValue)> for ObjectFields {
    fn extend<I: IntoIterator<Item = (String, MacroValue)>>(&mut self, iter: I) {
        for (name, value) in iter {
            self.insert(name, value);
        }
    }
}

impl<const N: usize> From<[(String, MacroValue); N]> for ObjectFields {
    fn from(fields: [(String, MacroValue); N]) -> Self {
        fields.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(number: usize) -> String {
        format!("field{number}")
    }

    fn order(fields: &ObjectFields) -> Vec<(String, MacroValue)> {
        fields
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    }

    #[test]
    fn a_new_field_goes_last_and_an_update_keeps_its_place() {
        let mut fields = ObjectFields::new();
        for key in ["zeta", "alpha", "mid"] {
            fields.insert(key.to_string(), MacroValue::Int(1));
        }
        fields.insert("alpha".to_string(), MacroValue::Int(2));
        assert_eq!(
            fields.keys().map(String::as_str).collect::<Vec<_>>(),
            ["zeta", "alpha", "mid"]
        );
        assert_eq!(fields.get("alpha"), Some(&MacroValue::Int(2)));
    }

    #[test]
    fn a_removed_field_comes_back_last() {
        let mut fields: ObjectFields = ["a", "b", "c"]
            .map(|key| (key.to_string(), MacroValue::Null))
            .into();
        assert_eq!(fields.remove("a"), Some(MacroValue::Null));
        assert_eq!(fields.remove("a"), None);
        fields.insert("a".to_string(), MacroValue::Null);
        assert_eq!(
            fields.keys().map(String::as_str).collect::<Vec<_>>(),
            ["b", "c", "a"]
        );
    }

    #[test]
    fn visible_skips_internal_entries_and_keeps_order() {
        let fields: ObjectFields = ["zeta", "__type__", "alpha", "__data__", "__x", "a__", "__"]
            .map(|key| (key.to_string(), MacroValue::Null))
            .into();
        assert_eq!(fields.len(), 7);
        assert_eq!(
            fields
                .visible()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>(),
            ["zeta", "alpha", "__x", "a__", "__"]
        );
        assert_eq!(fields.iter().count(), 7);
        assert!(ObjectFields::is_internal("__type__") && ObjectFields::is_internal("__a__"));
        assert!(!ObjectFields::is_internal("____") && !ObjectFields::is_internal("type"));
    }

    #[test]
    fn equality_ignores_order() {
        let forward: ObjectFields = [("a", 1), ("b", 2)]
            .map(|(key, number)| (key.to_string(), MacroValue::Int(number)))
            .into();
        let backward: ObjectFields = [("b", 2), ("a", 1)]
            .map(|(key, number)| (key.to_string(), MacroValue::Int(number)))
            .into();
        let other: ObjectFields = [("b", 2), ("a", 3)]
            .map(|(key, number)| (key.to_string(), MacroValue::Int(number)))
            .into();
        assert_eq!(forward, backward);
        assert_ne!(forward, other);
        assert_ne!(forward, ObjectFields::new());
    }

    /// A random mix of sets, deletes and re-adds over a pool of names that
    /// crosses the point where the index starts and stops, checked against a
    /// plain list after every step.
    #[test]
    fn order_follows_insertion_through_random_sets_and_deletes() {
        for seed in 1..=20u64 {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut fields = ObjectFields::new();
            let mut model: Vec<(String, MacroValue)> = Vec::new();
            for step in 0..2000 {
                let key = name((next() % 40) as usize);
                // Sets dominate at first, deletes later, so the size moves across the limit.
                let delete = next() % 100 < if (step / 250) % 2 == 0 { 25 } else { 70 };
                if delete {
                    let expected = model
                        .iter()
                        .position(|(stored, _)| *stored == key)
                        .map(|position| model.remove(position).1);
                    assert_eq!(fields.remove(&key), expected, "seed {seed} step {step}");
                } else {
                    let value = MacroValue::Int(step);
                    match model.iter_mut().find(|(stored, _)| *stored == key) {
                        Some(entry) => entry.1 = value.clone(),
                        None => model.push((key.clone(), value.clone())),
                    }
                    fields.insert(key, value);
                }
                assert_eq!(order(&fields), model, "seed {seed} step {step}");
                assert_eq!(fields.len(), model.len());
                for probe in 0..40 {
                    let probe = name(probe);
                    assert_eq!(
                        fields.get(&probe),
                        model
                            .iter()
                            .find(|(stored, _)| *stored == probe)
                            .map(|(_, value)| value),
                        "seed {seed} step {step} field {probe}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_large_object_is_not_scanned() {
        let mut fields = ObjectFields::new();
        for number in 0..50_000 {
            fields.insert(name(number), MacroValue::Int(number as i64));
        }
        for number in 0..50_000 {
            assert_eq!(
                fields.get(&name(number)),
                Some(&MacroValue::Int(number as i64))
            );
        }
        assert_eq!(fields.keys().next().map(String::as_str), Some("field0"));
    }
}
