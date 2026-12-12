//! The fields of an object value, in insertion order. Callers see only this
//! API: the order `iter`, `keys`, `values` and `into_iter` yield is the one
//! place field order is defined. Equality ignores order.
//!
//! An object is a shape and a slot array. The shape lists the field names in
//! order; the slot at the same position holds the value. Objects that were
//! given the same names in the same order share one shape, so building one
//! allocates its slots and no names. Adding a field moves the object to the
//! child shape for that name. An object that is too large for that, or loses
//! a field, gets a shape of its own that it changes in place.

use super::value::MacroValue;
use rustc_hash::FxHashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, PoisonError, RwLock};

/// A shape with more names than this finds them through an index.
const SCAN_LIMIT: usize = 16;
/// Shared shapes name at most this many fields.
const SHAPE_LIMIT: usize = 32;
/// Shared shapes the process keeps. Past it, objects get shapes of their own.
const SHAPE_BUDGET: usize = 100_000;

static SHAPES: AtomicUsize = AtomicUsize::new(0);
/// The id of the empty shape. Ids of the shapes made after it follow, and a
/// shape of one object has none.
const ROOT_ID: u32 = 1;
static ROOT: LazyLock<Arc<Shape>> = LazyLock::new(|| Arc::new(Shape::new(Vec::new(), ROOT_ID)));

/// The ordered field names of a group of objects.
pub struct Shape {
    names: Vec<String>,
    /// Position of each name, kept only above `SCAN_LIMIT` names.
    index: Option<FxHashMap<String, usize>>,
    /// Where the `__type__` entry is.
    type_slot: Option<usize>,
    /// The shape that adds one name to this one, for the name that came first,
    /// which is nearly always the only one. Read without a lock.
    first: OnceLock<(String, Arc<Shape>)>,
    /// The shapes for the other names. Empty for a shape of one object.
    transitions: RwLock<FxHashMap<String, Arc<Shape>>>,
    /// Names a shared shape, which never changes; zero for a shape of one object.
    id: u32,
}

impl Shape {
    fn new(names: Vec<String>, id: u32) -> Self {
        let mut shape = Self {
            names,
            index: None,
            type_slot: None,
            first: OnceLock::new(),
            transitions: RwLock::new(FxHashMap::default()),
            id,
        };
        shape.reindex();
        shape
    }

    fn reindex(&mut self) {
        self.type_slot = self.names.iter().position(|name| name == "__type__");
        self.index = (self.names.len() > SCAN_LIMIT).then(|| {
            self.names
                .iter()
                .enumerate()
                .map(|(position, name)| (name.clone(), position))
                .collect()
        });
    }

    /// Adds a name last, to a shape of one object.
    fn push(&mut self, name: String) {
        let position = self.names.len();
        if name == "__type__" {
            self.type_slot = Some(position);
        }
        match &mut self.index {
            Some(index) => {
                index.insert(name.clone(), position);
                self.names.push(name);
            }
            None => {
                self.names.push(name);
                if self.names.len() > SCAN_LIMIT {
                    self.reindex();
                }
            }
        }
    }

    /// The shared shape for `names`, which must all differ.
    pub fn of(names: &[String]) -> Arc<Shape> {
        debug_assert!(
            names
                .iter()
                .enumerate()
                .all(|(at, name)| !names[..at].contains(name))
        );
        let mut shape = Arc::clone(&ROOT);
        for name in names {
            match shape.child(name) {
                Some(child) => shape = child,
                None => return Arc::new(Self::new(names.to_vec(), 0)),
            }
        }
        shape
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    fn position(&self, name: &str) -> Option<usize> {
        match &self.index {
            Some(index) => index.get(name).copied(),
            None => self.names.iter().position(|known| known == name),
        }
    }

    /// The shared shape with `name` added last, or none when this shape is not
    /// shared, is full, or the process holds as many shapes as it keeps.
    fn child(&self, name: &str) -> Option<Arc<Shape>> {
        if self.id == 0 || self.names.len() >= SHAPE_LIMIT {
            return None;
        }
        if let Some((first, child)) = self.first.get()
            && first == name
        {
            return Some(Arc::clone(child));
        }
        let known = self
            .transitions
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(name)
            .cloned();
        if known.is_some() {
            return known;
        }
        let mut transitions = self
            .transitions
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((first, child)) = self.first.get()
            && first == name
        {
            return Some(Arc::clone(child));
        }
        if let Some(child) = transitions.get(name) {
            return Some(Arc::clone(child));
        }
        let made = SHAPES.fetch_add(1, Ordering::Relaxed);
        if made >= SHAPE_BUDGET {
            SHAPES.fetch_sub(1, Ordering::Relaxed);
            return None;
        }
        let mut names = Vec::with_capacity(self.names.len() + 1);
        names.extend(self.names.iter().cloned());
        names.push(name.to_string());
        let child = Arc::new(Self::new(names, ROOT_ID + 1 + made as u32));
        // The write lock makes this the only place a first name is chosen.
        if self
            .first
            .set((name.to_string(), Arc::clone(&child)))
            .is_err()
        {
            transitions.insert(name.to_string(), Arc::clone(&child));
        }
        Some(child)
    }
}

impl Clone for Shape {
    /// A copy of the names that belongs to one object.
    fn clone(&self) -> Self {
        Self::new(self.names.clone(), 0)
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(&self.names).finish()
    }
}

/// Where one read site found its field last: the shape and the slot. A site
/// reads one name. A shared shape never changes, so a later object of that
/// shape has the field at that slot. Zero is empty.
#[derive(Default)]
pub struct FieldCache(AtomicU64);

impl FieldCache {
    fn pack(shape: u32, slot: usize) -> u64 {
        (u64::from(shape) << 32) | slot as u64
    }
}

impl Clone for FieldCache {
    fn clone(&self) -> Self {
        Self(AtomicU64::new(self.0.load(Ordering::Relaxed)))
    }
}

impl fmt::Debug for FieldCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FieldCache")
    }
}

#[derive(Clone)]
pub struct ObjectFields {
    shape: Arc<Shape>,
    slots: Vec<MacroValue>,
}

impl Default for ObjectFields {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectFields {
    pub fn new() -> Self {
        Self {
            shape: Arc::clone(&ROOT),
            slots: Vec::new(),
        }
    }

    /// An object whose fields are `shape`'s names, holding `slots` in order.
    pub fn from_shape(shape: Arc<Shape>, slots: Vec<MacroValue>) -> Self {
        assert_eq!(shape.len(), slots.len(), "a value for every field");
        Self { shape, slots }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Whether both objects have the same names in the same order, as one shape.
    pub fn same_shape(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shape, &other.shape)
    }

    pub fn get(&self, name: &str) -> Option<&MacroValue> {
        self.shape
            .position(name)
            .map(|position| &self.slots[position])
    }

    /// `get`, going through `cache` for a shared shape: a hit is an index, and a
    /// miss looks the name up and fills the cache.
    #[inline]
    pub fn get_cached(&self, name: &str, cache: &FieldCache) -> Option<&MacroValue> {
        let id = self.shape.id;
        let entry = cache.0.load(Ordering::Relaxed);
        if id != 0 && entry >> 32 == u64::from(id) {
            return self.slots.get(entry as u32 as usize);
        }
        let position = self.shape.position(name)?;
        if id != 0 {
            cache
                .0
                .store(FieldCache::pack(id, position), Ordering::Relaxed);
        }
        Some(&self.slots[position])
    }

    /// `set`, going through `cache` for a shared shape: a hit replaces the slot,
    /// and a miss looks the name up and fills the cache. A name that is not
    /// there is added and leaves the cache alone.
    #[inline]
    pub fn set_cached(
        &mut self,
        name: &str,
        value: MacroValue,
        cache: &FieldCache,
    ) -> Option<MacroValue> {
        let id = self.shape.id;
        let entry = cache.0.load(Ordering::Relaxed);
        if id != 0
            && entry >> 32 == u64::from(id)
            && let Some(slot) = self.slots.get_mut(entry as u32 as usize)
        {
            return Some(std::mem::replace(slot, value));
        }
        let Some(position) = self.shape.position(name) else {
            return self.set(name, value);
        };
        if id != 0 {
            cache
                .0
                .store(FieldCache::pack(id, position), Ordering::Relaxed);
        }
        Some(std::mem::replace(&mut self.slots[position], value))
    }

    /// `get_mut`, going through `cache` the way `get_cached` does.
    #[inline]
    pub fn get_mut_cached(&mut self, name: &str, cache: &FieldCache) -> Option<&mut MacroValue> {
        let id = self.shape.id;
        let entry = cache.0.load(Ordering::Relaxed);
        let position = if id != 0 && entry >> 32 == u64::from(id) {
            entry as u32 as usize
        } else {
            let position = self.shape.position(name)?;
            if id != 0 {
                cache
                    .0
                    .store(FieldCache::pack(id, position), Ordering::Relaxed);
            }
            position
        };
        self.slots.get_mut(position)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut MacroValue> {
        let position = self.shape.position(name)?;
        Some(&mut self.slots[position])
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.shape.position(name).is_some()
    }

    /// The `__type__` entry, which the shape locates.
    pub fn class_of(&self) -> Option<&MacroValue> {
        self.shape.type_slot.map(|slot| &self.slots[slot])
    }

    /// Makes the shape one this object alone changes.
    fn own_shape(&mut self) {
        let owned = self.shape.id == 0 && Arc::get_mut(&mut self.shape).is_some();
        if !owned {
            self.shape = Arc::new(Shape::clone(&self.shape));
        }
    }

    /// Sets a field, which keeps its place when it is already there. A new
    /// field goes last. A name is copied only for an object with a shape of
    /// its own.
    pub fn set(&mut self, name: &str, value: MacroValue) -> Option<MacroValue> {
        if let Some(position) = self.shape.position(name) {
            return Some(std::mem::replace(&mut self.slots[position], value));
        }
        match self.shape.child(name) {
            Some(child) => self.shape = child,
            None => {
                self.own_shape();
                let shape = Arc::get_mut(&mut self.shape).expect("a shape of its own");
                shape.push(name.to_string());
            }
        }
        self.slots.push(value);
        None
    }

    pub fn insert(&mut self, name: String, value: MacroValue) -> Option<MacroValue> {
        self.set(&name, value)
    }

    /// Removes a field. Adding it again puts it last.
    pub fn remove(&mut self, name: &str) -> Option<MacroValue> {
        let position = self.shape.position(name)?;
        self.own_shape();
        let shape = Arc::get_mut(&mut self.shape).expect("a shape of its own");
        shape.names.remove(position);
        shape.reindex();
        Some(self.slots.remove(position))
    }

    /// Whether `name` is an entry the macro runtime keeps on an object (its
    /// class, a backing value) rather than a field the program declared. The
    /// form `__name__` is reserved for them.
    pub fn is_internal(name: &str) -> bool {
        name.len() > 4 && name.starts_with("__") && name.ends_with("__")
    }

    /// Every entry, internal ones included, for copying and comparing.
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            names: self.shape.names.iter(),
            slots: self.slots.iter(),
        }
    }

    /// The fields the program declared, in order. Anything the program can list
    /// (`Reflect.fields`, printing, Json, `for`) comes through here.
    pub fn visible(&self) -> impl DoubleEndedIterator<Item = (&String, &MacroValue)> {
        self.iter().filter(|(name, _)| !Self::is_internal(name))
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &String> {
        self.shape.names.iter()
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = &MacroValue> {
        self.slots.iter()
    }
}

/// Fields in insertion order.
pub struct Iter<'a> {
    names: std::slice::Iter<'a, String>,
    slots: std::slice::Iter<'a, MacroValue>,
}

impl<'a> Iterator for Iter<'a> {
    type Item = (&'a String, &'a MacroValue);

    fn next(&mut self) -> Option<Self::Item> {
        Some((self.names.next()?, self.slots.next()?))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.names.size_hint()
    }
}

impl DoubleEndedIterator for Iter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        Some((self.names.next_back()?, self.slots.next_back()?))
    }
}

impl ExactSizeIterator for Iter<'_> {}

impl PartialEq for ObjectFields {
    fn eq(&self, other: &Self) -> bool {
        if self.same_shape(other) {
            return self.slots == other.slots;
        }
        self.len() == other.len()
            && self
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
    type IntoIter = std::iter::Zip<std::vec::IntoIter<String>, std::vec::IntoIter<MacroValue>>;

    fn into_iter(self) -> Self::IntoIter {
        self.shape.names.clone().into_iter().zip(self.slots)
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

    fn names(count: usize) -> Vec<String> {
        (0..count).map(name).collect()
    }

    fn built(names: &[String]) -> ObjectFields {
        names
            .iter()
            .enumerate()
            .map(|(number, name)| (name.clone(), MacroValue::Int(number as i64)))
            .collect()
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
        assert!(!forward.same_shape(&backward));
        assert_eq!(forward, backward);
        assert_ne!(forward, other);
        assert_ne!(forward, ObjectFields::new());
    }

    #[test]
    fn the_class_entry_is_found_wherever_it_sits() {
        let mut fields = ObjectFields::new();
        assert!(fields.class_of().is_none());
        fields.insert("first".to_string(), MacroValue::Int(1));
        fields.insert("__type__".to_string(), MacroValue::from_str("Shape"));
        fields.insert("last".to_string(), MacroValue::Int(2));
        assert_eq!(fields.class_of(), Some(&MacroValue::from_str("Shape")));
        fields.remove("first");
        assert_eq!(fields.class_of(), Some(&MacroValue::from_str("Shape")));
        fields.remove("__type__");
        assert!(fields.class_of().is_none());
    }

    #[test]
    fn objects_given_the_same_names_in_the_same_order_share_a_shape() {
        let list = names(5);
        let by_insertion = built(&list);
        let by_shape =
            ObjectFields::from_shape(Shape::of(&list), (0..5).map(MacroValue::Int).collect());
        assert!(by_insertion.same_shape(&by_shape));
        assert_eq!(by_insertion, by_shape);
        let mut reversed = list.clone();
        reversed.reverse();
        assert!(!built(&reversed).same_shape(&by_insertion));
        let mut longer = built(&list);
        longer.insert("more".to_string(), MacroValue::Null);
        assert!(!longer.same_shape(&by_insertion));
        assert_eq!(by_insertion.len(), 5);
    }

    #[test]
    fn a_cache_reads_the_slot_for_every_object_of_its_shape() {
        let cache = FieldCache::default();
        let first = built(&names(4));
        assert_eq!(
            first.get_cached("field2", &cache),
            Some(&MacroValue::Int(2))
        );
        let mut second = built(&names(4));
        second.set("field2", MacroValue::Int(20));
        assert_eq!(
            second.get_cached("field2", &cache),
            Some(&MacroValue::Int(20))
        );
        let other = built(&names(6));
        assert_eq!(
            other.get_cached("field2", &cache),
            Some(&MacroValue::Int(2))
        );
        assert_eq!(
            other.get_cached("field5", &FieldCache::default()),
            Some(&MacroValue::Int(5))
        );
        assert_eq!(
            first.get_cached("field2", &cache),
            Some(&MacroValue::Int(2))
        );
        assert_eq!(first.get_cached("missing", &FieldCache::default()), None);
        let forward = built(&["x".to_string(), "y".to_string()]);
        let backward = built(&["y".to_string(), "x".to_string()]);
        let site = FieldCache::default();
        for _ in 0..2 {
            assert_eq!(forward.get_cached("x", &site), Some(&MacroValue::Int(0)));
            assert_eq!(backward.get_cached("x", &site), Some(&MacroValue::Int(1)));
        }
    }

    #[test]
    fn a_write_through_a_cache_replaces_the_slot_and_adds_a_missing_field() {
        let site = FieldCache::default();
        let mut first = built(&names(4));
        let mut second = built(&names(4));
        assert_eq!(
            first.set_cached("field2", MacroValue::Int(20), &site),
            Some(MacroValue::Int(2))
        );
        assert_eq!(
            second.set_cached("field2", MacroValue::Int(30), &site),
            Some(MacroValue::Int(2))
        );
        assert_eq!(first.get("field2"), Some(&MacroValue::Int(20)));
        assert_eq!(second.get("field2"), Some(&MacroValue::Int(30)));
        assert_eq!(
            first.set_cached("extra", MacroValue::Int(7), &FieldCache::default()),
            None
        );
        assert_eq!(first.len(), 5);
        assert_eq!(first.keys().last().map(String::as_str), Some("extra"));
        let backward = built(&["field3".to_string(), "field2".to_string()]);
        let mut other = backward.clone();
        assert_eq!(
            other.set_cached("field2", MacroValue::Int(9), &site),
            Some(MacroValue::Int(1))
        );
        assert_eq!(other.get("field3"), Some(&MacroValue::Int(0)));
        let mut wide = built(&names(SHAPE_LIMIT + 4));
        let last = name(SHAPE_LIMIT + 3);
        let wide_site = FieldCache::default();
        assert!(
            wide.set_cached(&last, MacroValue::Int(-1), &wide_site)
                .is_some()
        );
        assert_eq!(wide_site.0.load(Ordering::Relaxed), 0);
        assert_eq!(wide.get(&last), Some(&MacroValue::Int(-1)));
    }

    #[test]
    fn a_cache_follows_a_field_that_moves_when_another_is_removed() {
        let cache = FieldCache::default();
        let mut object = built(&names(4));
        assert_eq!(
            object.get_cached("field3", &cache),
            Some(&MacroValue::Int(3))
        );
        object.remove("field1");
        assert_eq!(
            object.get_cached("field3", &cache),
            Some(&MacroValue::Int(3))
        );
        object.set("field1", MacroValue::Int(9));
        assert_eq!(
            object.get_cached("field1", &FieldCache::default()),
            Some(&MacroValue::Int(9))
        );
        assert_eq!(
            object.get_cached("field3", &cache),
            Some(&MacroValue::Int(3))
        );
    }

    #[test]
    fn a_cache_is_not_filled_from_an_object_with_a_shape_of_its_own() {
        let cache = FieldCache::default();
        let wide = built(&names(SHAPE_LIMIT + 4));
        let last = name(SHAPE_LIMIT + 3);
        assert_eq!(
            wide.get_cached(&last, &cache),
            Some(&MacroValue::Int(SHAPE_LIMIT as i64 + 3))
        );
        assert_eq!(cache.0.load(Ordering::Relaxed), 0);
        let small = built(&names(2));
        assert_eq!(
            small.get_cached("field1", &cache),
            Some(&MacroValue::Int(1))
        );
    }

    #[test]
    fn changing_one_object_leaves_the_others_on_a_shared_shape_alone() {
        let list = names(4);
        let mut changed = built(&list);
        let untouched = built(&list);
        changed.remove("field1");
        changed.insert("extra".to_string(), MacroValue::Null);
        assert_eq!(
            changed.keys().map(String::as_str).collect::<Vec<_>>(),
            ["field0", "field2", "field3", "extra"]
        );
        assert_eq!(untouched.keys().count(), 4);
        assert!(untouched.contains_key("field1") && !untouched.contains_key("extra"));
        assert!(built(&list).same_shape(&untouched));
    }

    #[test]
    fn an_object_past_the_shared_limit_owns_its_shape_and_copies_stay_apart() {
        let list = names(SHAPE_LIMIT + 8);
        let original = built(&list);
        assert!(!original.same_shape(&built(&list)));
        let mut copy = original.clone();
        copy.insert("extra".to_string(), MacroValue::Null);
        copy.remove("field3");
        assert_eq!(original.len(), SHAPE_LIMIT + 8);
        assert!(original.contains_key("field3") && !original.contains_key("extra"));
        assert!(copy.contains_key("extra") && !copy.contains_key("field3"));
        // A shape handed out for such a list is not changed by the objects built on it.
        let shape = Shape::of(&list);
        let slots: Vec<_> = (0..list.len()).map(|_| MacroValue::Null).collect();
        let mut one = ObjectFields::from_shape(Arc::clone(&shape), slots.clone());
        let two = ObjectFields::from_shape(Arc::clone(&shape), slots);
        one.insert("extra".to_string(), MacroValue::Null);
        one.remove("field0");
        assert_eq!(shape.len(), SHAPE_LIMIT + 8);
        assert_eq!(two.len(), SHAPE_LIMIT + 8);
        assert!(two.contains_key("field0") && !two.contains_key("extra"));
    }

    #[test]
    fn threads_that_name_the_same_fields_get_the_same_shape() {
        let list = names(12);
        let shapes: Vec<_> = (0..8)
            .map(|_| {
                let list = list.clone();
                std::thread::spawn(move || Shape::of(&list))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert!(shapes.iter().all(|shape| Arc::ptr_eq(shape, &shapes[0])));
    }

    /// A random mix of sets, deletes and re-adds over a pool of names that
    /// crosses the points where a shape gets an index and where an object
    /// stops sharing its shape, checked against a plain list after every step.
    #[test]
    fn order_follows_insertion_through_random_sets_and_deletes() {
        const POOL: usize = 80;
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
                let key = name((next() % POOL as u64) as usize);
                // Mostly sets, then mixed, then mostly deletes, so the size
                // moves across both limits and back.
                let delete = next() % 100 < [10, 25, 70][(step / 250) % 3];
                if delete {
                    let expected = model
                        .iter()
                        .position(|(stored, _)| *stored == key)
                        .map(|position| model.remove(position).1);
                    assert_eq!(fields.remove(&key), expected, "seed {seed} step {step}");
                } else {
                    let value = MacroValue::Int(step as i64);
                    match model.iter_mut().find(|(stored, _)| *stored == key) {
                        Some(entry) => entry.1 = value.clone(),
                        None => model.push((key.clone(), value.clone())),
                    }
                    fields.insert(key, value);
                }
                assert_eq!(order(&fields), model, "seed {seed} step {step}");
                assert_eq!(fields.len(), model.len());
                for probe in 0..POOL {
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
