//! The entries of a Map value, in insertion order. String and Int keys, which
//! nearly every Map uses, are found through a hash index instead of a scan.

use super::value::MacroValue;
use rustc_hash::FxHashMap;
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub struct MapEntries {
    entries: Vec<(MacroValue, MacroValue)>,
    strings: FxHashMap<Arc<str>, usize>,
    ints: FxHashMap<i64, usize>,
    /// Positions of the entries the index does not cover.
    other: Vec<usize>,
}

/// How a key is found.
enum Key<'a> {
    Text(&'a str),
    Int(i64),
    Other,
}

fn key_of(key: &MacroValue) -> Key<'_> {
    match key.underlying() {
        MacroValue::String(text) => Key::Text(text),
        MacroValue::Int(number) => Key::Int(*number),
        _ => Key::Other,
    }
}

impl MapEntries {
    pub fn new() -> Self {
        Self::default()
    }

    fn index(&mut self, position: usize) {
        match self.entries[position].0.underlying() {
            MacroValue::String(text) => {
                let text = Arc::clone(text);
                self.strings.entry(text).or_insert(position);
            }
            MacroValue::Int(number) => {
                let number = *number;
                self.ints.entry(number).or_insert(position);
            }
            _ => self.other.push(position),
        }
    }

    fn reindex(&mut self) {
        self.strings.clear();
        self.ints.clear();
        self.other.clear();
        for position in 0..self.entries.len() {
            self.index(position);
        }
    }

    /// Where the entry for `key` is. Keys are the same by `map_key_eq`.
    fn position(&self, key: &MacroValue) -> Option<usize> {
        match key_of(key) {
            Key::Text(text) => self.strings.get(text).copied(),
            Key::Int(number) => self.ints.get(&number).copied().or_else(|| {
                self.other
                    .iter()
                    .copied()
                    .find(|&position| self.entries[position].0.map_key_eq(key))
            }),
            Key::Other => self
                .entries
                .iter()
                .position(|(stored, _)| stored.map_key_eq(key)),
        }
    }

    pub fn get(&self, key: &MacroValue) -> Option<&MacroValue> {
        self.position(key).map(|position| &self.entries[position].1)
    }

    pub fn contains(&self, key: &MacroValue) -> bool {
        self.position(key).is_some()
    }

    /// Sets the value of `key`, which keeps its place when it is already there.
    pub fn insert(&mut self, key: MacroValue, value: MacroValue) {
        match self.position(&key) {
            Some(position) => self.entries[position].1 = value,
            None => {
                self.entries.push((key, value));
                self.index(self.entries.len() - 1);
            }
        }
    }

    pub fn remove(&mut self, key: &MacroValue) -> bool {
        let Some(position) = self.position(key) else {
            return false;
        };
        self.entries.remove(position);
        self.reindex();
        true
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.strings.clear();
        self.ints.clear();
        self.other.clear();
    }
}

impl std::ops::Deref for MapEntries {
    type Target = [(MacroValue, MacroValue)];

    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl From<Vec<(MacroValue, MacroValue)>> for MapEntries {
    fn from(entries: Vec<(MacroValue, MacroValue)>) -> Self {
        let mut map = Self {
            entries,
            ..Self::default()
        };
        map.reindex();
        map
    }
}

impl FromIterator<(MacroValue, MacroValue)> for MapEntries {
    fn from_iter<I: IntoIterator<Item = (MacroValue, MacroValue)>>(iter: I) -> Self {
        iter.into_iter().collect::<Vec<_>>().into()
    }
}

impl PartialEq for MapEntries {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> MacroValue {
        MacroValue::String(Arc::from(value))
    }

    #[test]
    fn keeps_insertion_order_and_replaces_in_place() {
        let mut map = MapEntries::new();
        map.insert(text("b"), MacroValue::Int(1));
        map.insert(text("a"), MacroValue::Int(2));
        map.insert(text("b"), MacroValue::Int(3));
        let order: Vec<_> = map.iter().cloned().collect();
        assert_eq!(
            order,
            vec![
                (text("b"), MacroValue::Int(3)),
                (text("a"), MacroValue::Int(2))
            ]
        );
        assert_eq!(map.get(&text("a")), Some(&MacroValue::Int(2)));
    }

    #[test]
    fn numbers_match_by_value_across_int_and_float() {
        let mut map = MapEntries::new();
        map.insert(MacroValue::Float(2.0), text("float"));
        map.insert(MacroValue::Int(3), text("int"));
        assert_eq!(map.get(&MacroValue::Int(2)), Some(&text("float")));
        assert_eq!(map.get(&MacroValue::Float(3.0)), Some(&text("int")));
        assert!(!map.contains(&MacroValue::Int(4)));
        map.insert(MacroValue::Int(2), text("replaced"));
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&MacroValue::Float(2.0)), Some(&text("replaced")));
    }

    #[test]
    fn removal_keeps_later_keys_findable() {
        let mut map = MapEntries::new();
        for number in 0..50 {
            map.insert(text(&format!("k{number}")), MacroValue::Int(number));
            map.insert(MacroValue::Int(number), MacroValue::Int(number * 10));
        }
        assert!(map.remove(&text("k10")));
        assert!(map.remove(&MacroValue::Int(20)));
        assert!(!map.remove(&text("k10")));
        assert!(!map.contains(&text("k10")) && !map.contains(&MacroValue::Int(20)));
        for number in (0..50).filter(|number| *number != 10) {
            assert_eq!(
                map.get(&text(&format!("k{number}"))),
                Some(&MacroValue::Int(number))
            );
        }
        for number in (0..50).filter(|number| *number != 20) {
            assert_eq!(
                map.get(&MacroValue::Int(number)),
                Some(&MacroValue::Int(number * 10))
            );
        }
        assert_eq!(map.len(), 98);
    }

    #[test]
    fn a_large_map_is_not_scanned() {
        let mut map = MapEntries::new();
        for number in 0..50_000 {
            map.insert(text(&format!("key{number}")), MacroValue::Int(number));
        }
        for number in 0..50_000 {
            assert_eq!(
                map.get(&text(&format!("key{number}"))),
                Some(&MacroValue::Int(number))
            );
        }
    }
}
