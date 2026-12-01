//! A name-keyed map whose earlier entries several registries read without
//! copying them.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Entries live in `shared`, which other maps may read too, or in `own`, which
/// takes every write and answers first.
pub(super) struct SharedMap<V> {
    shared: Arc<BTreeMap<String, V>>,
    own: BTreeMap<String, V>,
}

impl<V> Default for SharedMap<V> {
    fn default() -> Self {
        Self {
            shared: Default::default(),
            own: BTreeMap::new(),
        }
    }
}

impl<V: Clone> SharedMap<V> {
    pub(super) fn get(&self, key: &str) -> Option<&V> {
        self.own.get(key).or_else(|| self.shared.get(key))
    }

    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.own.is_empty() && self.shared.is_empty()
    }

    pub(super) fn insert(&mut self, key: String, value: V) {
        self.own.insert(key, value);
    }

    /// The entry to change, copied into `own` first when it is shared.
    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        if !self.own.contains_key(key) {
            let value = self.shared.get(key)?.clone();
            self.own.insert(key.to_string(), value);
        }
        self.own.get_mut(key)
    }

    /// As `get_mut`, adding `value` where there is no entry.
    pub(super) fn get_mut_or_insert(&mut self, key: &str, value: V) -> &mut V {
        let shared = &self.shared;
        self.own
            .entry(key.to_string())
            .or_insert_with(|| shared.get(key).cloned().unwrap_or(value))
    }

    /// Entries in key order.
    pub(super) fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        let mut own = self.own.iter().peekable();
        let mut shared = self.shared.iter().peekable();
        std::iter::from_fn(move || match (own.peek(), shared.peek()) {
            (Some((a, _)), Some((b, _))) => match a.cmp(b) {
                Ordering::Less => own.next(),
                Ordering::Greater => shared.next(),
                Ordering::Equal => {
                    shared.next();
                    own.next()
                }
            },
            (Some(_), None) => own.next(),
            (None, _) => shared.next(),
        })
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &String> {
        self.iter().map(|(key, _)| key)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, value)| value)
    }

    /// Another map with these entries, reading them from here on without a
    /// copy.
    pub(super) fn share(&mut self) -> Self {
        if !self.own.is_empty() {
            let own = std::mem::take(&mut self.own);
            Arc::make_mut(&mut self.shared).extend(own);
        }
        Self {
            shared: Arc::clone(&self.shared),
            own: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_map_reads_and_writes_as_one_map() {
        let mut first = SharedMap::default();
        first.insert("a".to_string(), vec![1]);
        first.insert("c".to_string(), vec![3]);
        let mut second = first.share();
        second.insert("b".to_string(), vec![2]);
        second.get_mut("c").unwrap().push(30);
        second.get_mut_or_insert("a", Vec::new()).push(10);
        second.get_mut_or_insert("d", Vec::new()).push(4);
        assert_eq!(
            second.iter().collect::<Vec<_>>(),
            [
                (&"a".to_string(), &vec![1, 10]),
                (&"b".to_string(), &vec![2]),
                (&"c".to_string(), &vec![3, 30]),
                (&"d".to_string(), &vec![4]),
            ]
        );
        // The map it came from, and later shares of it, are unaffected.
        assert_eq!(first.get("c"), Some(&vec![3]));
        first.insert("e".to_string(), vec![5]);
        assert_eq!(first.share().get("e"), Some(&vec![5]));
        assert!(!second.contains_key("e"));
        assert_eq!(second.get("a"), Some(&vec![1, 10]));
    }
}
