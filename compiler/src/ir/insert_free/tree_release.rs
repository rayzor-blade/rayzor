//! Release of a tree built by a function that returns only its own nodes.
//!
//! A builder returns objects of one class that it allocated, or received from a
//! builder of that class, and stores them nowhere but in such objects. When
//! nothing that receives the root keeps or writes an object reached from it,
//! the root is the only way to the tree: the tree is built in a region of its
//! own, and the region is released after the root's last use. Applied to
//! builders that recurse.

use super::{AllocFuncIds, alloc_type_ids, const_ints, may_hold_address};
use crate::ir::blocks::IrTerminator;
use crate::ir::functions::{IrFunctionId, IrParameter};
use crate::ir::instructions::{IrInstruction, OwnershipMode};
use crate::ir::{IrFunction, IrId, IrModule, IrType, IrValue};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const REGION_NEW: &str = "haxe_region_new";
pub(super) const REGION_ALLOC: &str = "haxe_region_alloc";
pub(super) const REGION_FREE: &str = "haxe_region_free";

/// A parameter of a function.
type Param = (IrFunctionId, usize);

/// The trees of a module that can be released whole.
#[derive(Default)]
pub(super) struct Trees {
    /// Per function, the registers holding a tree only that function can
    /// reach, each with the builder that returned it.
    pub(super) roots: BTreeMap<IrFunctionId, BTreeMap<IrId, IrFunctionId>>,
    /// Each builder and the class it builds.
    builders: BTreeMap<IrFunctionId, u64>,
}

pub(super) fn releasable_trees(module: &IrModule, ids: &AllocFuncIds) -> Trees {
    let builders = builders(module, ids);
    // A single object is left to the passes that can remove its allocation;
    // only a builder that recurses makes structures of any size.
    let recursive = recursive(module, &builders);
    if recursive.is_empty() {
        return Trees::default();
    }
    let mut candidates = Vec::new();
    for (&fid, function) in &module.functions {
        for block in function.cfg.blocks.values() {
            for inst in &block.instructions {
                let IrInstruction::CallDirect {
                    dest: Some(root),
                    func_id,
                    ..
                } = inst
                else {
                    continue;
                };
                if !recursive.contains(func_id) {
                    continue;
                }
                if let Some(handed) = reads_only(function, *root, module) {
                    candidates.push((fid, *root, *func_id, handed));
                }
            }
        }
    }
    let writes = more_than_read(module, candidates.iter().flat_map(|c| c.3.iter().copied()));
    let mut roots: BTreeMap<IrFunctionId, BTreeMap<IrId, IrFunctionId>> = BTreeMap::new();
    for (fid, root, builder, handed) in candidates {
        if handed.iter().all(|p| !writes.contains(p)) {
            roots.entry(fid).or_default().insert(root, builder);
        }
    }
    Trees { roots, builders }
}

/// The builders of the same class that `fid` calls.
fn children<'a>(
    module: &'a IrModule,
    builders: &'a BTreeMap<IrFunctionId, u64>,
    fid: IrFunctionId,
) -> impl Iterator<Item = IrFunctionId> + 'a {
    let class = builders[&fid];
    module.functions[&fid]
        .cfg
        .blocks
        .values()
        .flat_map(|b| b.instructions.iter())
        .filter_map(move |inst| match inst {
            IrInstruction::CallDirect { func_id, .. } if builders.get(func_id) == Some(&class) => {
                Some(*func_id)
            }
            _ => None,
        })
}

/// A copy of each builder the roots need, which takes a region as its last
/// parameter, allocates its nodes there and passes it to the copies it calls.
/// Returns each builder's copy.
pub(super) fn build_in_regions(
    module: &mut IrModule,
    ids: &AllocFuncIds,
    trees: &Trees,
    allocate: IrFunctionId,
) -> BTreeMap<IrFunctionId, IrFunctionId> {
    let mut family: BTreeSet<IrFunctionId> = BTreeSet::new();
    let mut work: Vec<IrFunctionId> = trees
        .roots
        .values()
        .flat_map(|roots| roots.values().copied())
        .collect();
    while let Some(builder) = work.pop() {
        if family.insert(builder) {
            work.extend(children(module, &trees.builders, builder));
        }
    }
    let name = |module: &IrModule, builder: IrFunctionId| {
        format!("{}__region{}", module.functions[&builder].name, builder.0)
    };
    let mut copies = BTreeMap::new();
    let mut missing = Vec::new();
    for &builder in &family {
        let wanted = name(module, builder);
        match module.functions.values().find(|f| f.name == wanted) {
            Some(copy) => {
                copies.insert(builder, copy.id);
            }
            None => {
                copies.insert(builder, module.alloc_function_id());
                missing.push(builder);
            }
        }
    }
    for builder in missing {
        let mut copy = module.functions[&builder].clone();
        copy.id = copies[&builder];
        copy.name = name(module, builder);
        copy.qualified_name = copy
            .qualified_name
            .map(|q| format!("{q}__region{}", builder.0));
        let region_ty = IrType::Ptr(Box::new(IrType::U8));
        let nodes: BTreeSet<IrId> = alloc_type_ids(&copy, ids).into_keys().collect();
        let region = copy.alloc_reg();
        copy.register_types.insert(region, region_ty.clone());
        copy.signature.parameters.push(IrParameter {
            name: "region".to_string(),
            ty: region_ty,
            reg: region,
            by_ref: false,
        });
        let class = trees.builders[&builder];
        for block in copy.cfg.blocks.values_mut() {
            for inst in &mut block.instructions {
                let IrInstruction::CallDirect {
                    dest,
                    func_id,
                    args,
                    arg_ownership,
                    is_tail_call,
                    ..
                } = inst
                else {
                    continue;
                };
                if dest.is_some_and(|d| nodes.contains(&d)) && ids.malloc_ids.contains(func_id) {
                    *func_id = allocate;
                    args.insert(0, region);
                    arg_ownership.insert(0, OwnershipMode::Copy);
                } else if trees.builders.get(func_id) == Some(&class) {
                    *func_id = copies[func_id];
                    args.push(region);
                    arg_ownership.push(OwnershipMode::Copy);
                    *is_tail_call = false;
                }
            }
        }
        module.add_function(copy);
    }
    copies
}

/// The builders that call themselves, directly or through other builders of
/// their class.
fn recursive(module: &IrModule, builders: &BTreeMap<IrFunctionId, u64>) -> BTreeSet<IrFunctionId> {
    builders
        .keys()
        .copied()
        .filter(|&start| {
            let mut seen = BTreeSet::new();
            let mut work: Vec<IrFunctionId> = children(module, builders, start).collect();
            while let Some(next) = work.pop() {
                if next == start {
                    return true;
                }
                if seen.insert(next) {
                    work.extend(children(module, builders, next));
                }
            }
            false
        })
        .collect()
}

/// Every value in `function` that is the tree at `root` or an address in it.
pub(super) fn reach(function: &IrFunction, root: IrId) -> BTreeSet<IrId> {
    let mut set = BTreeSet::from([root]);
    let mut changed = true;
    while changed {
        changed = false;
        for block in function.cfg.blocks.values() {
            for inst in &block.instructions {
                let (dest, from) = match inst {
                    IrInstruction::GetElementPtr { dest, ptr, .. }
                    | IrInstruction::PtrAdd { dest, ptr, .. } => (*dest, set.contains(ptr)),
                    IrInstruction::Cast { dest, src, .. }
                    | IrInstruction::BitCast { dest, src, .. }
                    | IrInstruction::SsaBarrier { dest, src, .. }
                    | IrInstruction::Copy { dest, src } => (*dest, set.contains(src)),
                    IrInstruction::Select {
                        dest,
                        true_val,
                        false_val,
                        ..
                    } => (*dest, set.contains(true_val) || set.contains(false_val)),
                    IrInstruction::Load { dest, ptr, .. } => {
                        (*dest, set.contains(ptr) && holds_address(function, *dest))
                    }
                    _ => continue,
                };
                if from && set.insert(dest) {
                    changed = true;
                }
            }
        }
    }
    set
}

fn holds_address(function: &IrFunction, reg: IrId) -> bool {
    match function.signature.parameters.iter().find(|p| p.reg == reg) {
        Some(p) => !matches!(
            p.ty,
            IrType::Bool
                | IrType::I8
                | IrType::I16
                | IrType::I32
                | IrType::U8
                | IrType::U16
                | IrType::U32
                | IrType::F32
                | IrType::F64
        ),
        None => may_hold_address(function, reg),
    }
}

/// Whether `function` only reads what it reaches from `root`: nothing reached
/// is stored, returned, captured, merged or written through. Returns the callee
/// parameters it hands reached values to, which must only read them too.
fn reads_only(function: &IrFunction, root: IrId, module: &IrModule) -> Option<Vec<Param>> {
    let reach = reach(function, root);
    let mut handed = Vec::new();
    for block in function.cfg.blocks.values() {
        let merged =
            |phi: &crate::ir::IrPhiNode| phi.incoming.iter().any(|(_, v)| reach.contains(v));
        if block.phi_nodes.iter().any(merged) {
            return None;
        }
        for inst in &block.instructions {
            if !inst.uses().iter().any(|u| reach.contains(u)) {
                continue;
            }
            match inst {
                IrInstruction::GetElementPtr { .. }
                | IrInstruction::PtrAdd { .. }
                | IrInstruction::Cast { .. }
                | IrInstruction::BitCast { .. }
                | IrInstruction::SsaBarrier { .. }
                | IrInstruction::Copy { .. }
                | IrInstruction::Select { .. }
                | IrInstruction::Cmp { .. }
                | IrInstruction::Load { .. } => {}
                IrInstruction::CallDirect { func_id, args, .. } => {
                    callee(module, *func_id, args.len())?;
                    handed.extend(
                        args.iter()
                            .enumerate()
                            .filter(|(_, a)| reach.contains(a))
                            .map(|(i, _)| (*func_id, i)),
                    );
                }
                _ => return None,
            }
        }
        match &block.terminator {
            IrTerminator::Return { value: Some(v) } if reach.contains(v) => return None,
            IrTerminator::NoReturn { call } if reach.contains(call) => return None,
            _ => {}
        }
    }
    Some(handed)
}

/// The function a direct call enters, when it has a body and its arguments are
/// its parameters one for one.
fn callee(module: &IrModule, fid: IrFunctionId, args: usize) -> Option<&IrFunction> {
    module.functions.get(&fid).filter(|f| {
        !f.cfg.blocks.is_empty() && !f.signature.uses_sret && f.signature.parameters.len() == args
    })
}

/// The parameters, among those reached from `queries`, through which a function
/// or one it calls does more than read.
fn more_than_read(module: &IrModule, queries: impl Iterator<Item = Param>) -> BTreeSet<Param> {
    let mut handed: BTreeMap<Param, Option<Vec<Param>>> = BTreeMap::new();
    let mut work: Vec<Param> = queries.collect();
    while let Some(param) = work.pop() {
        if handed.contains_key(&param) {
            continue;
        }
        let function = &module.functions[&param.0];
        let reg = function.signature.parameters[param.1].reg;
        let next = reads_only(function, reg, module);
        if let Some(next) = &next {
            work.extend(next.iter().copied());
        }
        handed.insert(param, next);
    }
    // Recursion is read-only unless some call chain out of it is not.
    let mut writes: BTreeSet<Param> = handed
        .iter()
        .filter(|(_, next)| next.is_none())
        .map(|(p, _)| *p)
        .collect();
    loop {
        let more: Vec<Param> = handed
            .iter()
            .filter(|(p, next)| {
                !writes.contains(p)
                    && next
                        .as_ref()
                        .is_some_and(|n| n.iter().any(|q| writes.contains(q)))
            })
            .map(|(p, _)| *p)
            .collect();
        if more.is_empty() {
            return writes;
        }
        writes.extend(more);
    }
}

/// Builder functions, each with the class it builds.
fn builders(module: &IrModule, ids: &AllocFuncIds) -> BTreeMap<IrFunctionId, u64> {
    let mut set: BTreeMap<IrFunctionId, u64> = module
        .functions
        .iter()
        .filter(|(_, f)| matches!(f.signature.return_type, IrType::Ptr(_)))
        .filter_map(|(&fid, f)| {
            let types: BTreeSet<u64> = alloc_type_ids(f, ids).into_values().collect();
            (types.len() == 1).then(|| (fid, *types.first().unwrap()))
        })
        .collect();
    let mut initializers = BTreeMap::new();
    loop {
        let rejected: BTreeSet<IrFunctionId> = set
            .iter()
            .filter(|&(&fid, &class)| {
                builds(module, ids, fid, class, &set, &mut initializers).is_none()
            })
            .map(|(&fid, _)| fid)
            .collect();
        if rejected.is_empty() {
            return set;
        }
        set.retain(|fid, _| !rejected.contains(fid));
    }
}

/// Registers naming `of`'s keys through casts and copies, mapped to its values.
fn through_casts<T: Copy>(function: &IrFunction, mut of: BTreeMap<IrId, T>) -> BTreeMap<IrId, T> {
    let mut changed = true;
    while changed {
        changed = false;
        for block in function.cfg.blocks.values() {
            for inst in &block.instructions {
                let (IrInstruction::Cast { dest, src, .. }
                | IrInstruction::BitCast { dest, src, .. }
                | IrInstruction::SsaBarrier { dest, src, .. }
                | IrInstruction::Copy { dest, src }) = inst
                else {
                    continue;
                };
                if let Some(&value) = of.get(src) {
                    changed |= of.insert(*dest, value).is_none();
                }
            }
        }
    }
    of
}

/// Addresses of the fields of `objects`: the object and the slot.
fn field_addresses(
    function: &IrFunction,
    objects: &BTreeMap<IrId, IrId>,
) -> BTreeMap<IrId, (IrId, i64)> {
    let consts = const_ints(function);
    let mut fields = BTreeMap::new();
    for block in function.cfg.blocks.values() {
        for inst in &block.instructions {
            let IrInstruction::GetElementPtr {
                dest, ptr, indices, ..
            } = inst
            else {
                continue;
            };
            let (Some(&object), [index]) = (objects.get(ptr), indices.as_slice()) else {
                continue;
            };
            if let Some(&slot) = consts.get(index) {
                fields.insert(*dest, (object, slot));
            }
        }
    }
    fields
}

#[derive(Clone, Copy)]
enum Constant {
    Null,
    Number,
}

fn constants(function: &IrFunction) -> BTreeMap<IrId, Constant> {
    let mut out = BTreeMap::new();
    for block in function.cfg.blocks.values() {
        for inst in &block.instructions {
            let IrInstruction::Const { dest, value } = inst else {
                continue;
            };
            let kind = match value {
                IrValue::Null
                | IrValue::I32(0)
                | IrValue::I64(0)
                | IrValue::U32(0)
                | IrValue::U64(0) => Constant::Null,
                IrValue::Bool(_)
                | IrValue::I8(_)
                | IrValue::I16(_)
                | IrValue::I32(_)
                | IrValue::I64(_)
                | IrValue::U8(_)
                | IrValue::U16(_)
                | IrValue::U32(_)
                | IrValue::U64(_)
                | IrValue::F32(_)
                | IrValue::F64(_) => Constant::Number,
                _ => continue,
            };
            out.insert(*dest, kind);
        }
    }
    through_casts(function, out)
}

fn reads(function: &IrFunction, reg: IrId) -> bool {
    function.cfg.blocks.values().any(|b| {
        b.instructions.iter().any(|i| i.uses().contains(&reg))
            || b.phi_nodes
                .iter()
                .any(|p| p.incoming.iter().any(|(_, v)| *v == reg))
            || matches!(&b.terminator, IrTerminator::Return { value: Some(v) } if *v == reg)
            || matches!(&b.terminator, IrTerminator::CondBranch { condition, .. } if *condition == reg)
    })
}

fn terminator_read(terminator: &IrTerminator) -> Option<IrId> {
    match terminator {
        IrTerminator::CondBranch { condition, .. } => Some(*condition),
        IrTerminator::Switch { value, .. } => Some(*value),
        IrTerminator::NoReturn { call } => Some(*call),
        _ => None,
    }
}

/// `Some` if `fid` is a builder of `class`, given the other builders.
fn builds(
    module: &IrModule,
    ids: &AllocFuncIds,
    fid: IrFunctionId,
    class: u64,
    builders: &BTreeMap<IrFunctionId, u64>,
    initializers: &mut BTreeMap<IrFunctionId, Option<BTreeSet<usize>>>,
) -> Option<()> {
    let function = &module.functions[&fid];
    let allocs: BTreeSet<IrId> = alloc_type_ids(function, ids).into_keys().collect();
    let received = function.cfg.blocks.values().flat_map(|b| {
        b.instructions.iter().filter_map(|inst| match inst {
            IrInstruction::CallDirect {
                dest: Some(d),
                func_id,
                ..
            } if builders.get(func_id) == Some(&class) => Some(*d),
            _ => None,
        })
    });
    // Every name of every node, mapped to the node.
    let nodes = through_casts(
        function,
        allocs
            .iter()
            .copied()
            .chain(received)
            .map(|n| (n, n))
            .collect(),
    );
    let mut fields = field_addresses(function, &nodes);
    fields.retain(|_, (node, _)| allocs.contains(node));
    let constants = constants(function);
    let tracked = |v: &IrId| nodes.contains_key(v) || fields.contains_key(v);
    // A field holds a node, null or a number, never a pointer from elsewhere.
    let storable = |v: &IrId| {
        nodes.contains_key(v) || constants.contains_key(v) || !holds_address(function, *v)
    };
    for block in function.cfg.blocks.values() {
        if block
            .phi_nodes
            .iter()
            .any(|p| p.incoming.iter().any(|(_, v)| tracked(v)))
        {
            return None;
        }
        for inst in &block.instructions {
            match inst {
                IrInstruction::Cast { src, .. }
                | IrInstruction::BitCast { src, .. }
                | IrInstruction::SsaBarrier { src, .. }
                | IrInstruction::Copy { src, .. }
                    if !fields.contains_key(src) => {}
                IrInstruction::GetElementPtr { dest, ptr, .. } if nodes.contains_key(ptr) => {
                    if !fields.contains_key(dest) {
                        return None;
                    }
                }
                IrInstruction::Load { dest, ptr, .. } if tracked(ptr) => {
                    if reads(function, *dest) {
                        return None;
                    }
                }
                IrInstruction::Store { ptr, value, .. } if fields.contains_key(ptr) => {
                    let header = fields[ptr].1 == 0;
                    let fits = if header {
                        constants.contains_key(value)
                    } else {
                        storable(value)
                    };
                    if !fits {
                        return None;
                    }
                }
                IrInstruction::CallDirect { func_id, args, .. } if args.iter().any(tracked) => {
                    let receiver = *nodes.get(args.first()?)?;
                    if !allocs.contains(&receiver)
                        || args[1..].iter().any(|a| fields.contains_key(a))
                    {
                        return None;
                    }
                    callee(module, *func_id, args.len())?;
                    let stored = initializers
                        .entry(*func_id)
                        .or_insert_with(|| initializer(module, *func_id))
                        .as_ref()?;
                    for (k, arg) in args.iter().enumerate().skip(1) {
                        let fits = if stored.contains(&k) {
                            storable(arg)
                        } else {
                            !nodes.contains_key(arg)
                        };
                        if !fits {
                            return None;
                        }
                    }
                }
                other => {
                    if other.uses().iter().any(tracked) {
                        return None;
                    }
                }
            }
        }
        match &block.terminator {
            IrTerminator::Return { value: Some(v) } => {
                let null = matches!(constants.get(v), Some(Constant::Null));
                if !null && !nodes.contains_key(v) {
                    return None;
                }
            }
            other => {
                if terminator_read(other).is_some_and(|v| tracked(&v)) {
                    return None;
                }
            }
        }
    }
    Some(())
}

/// If `fid` is a constructor that only files its arguments away in its
/// receiver, the address parameters it stores there.
fn initializer(module: &IrModule, fid: IrFunctionId) -> Option<BTreeSet<usize>> {
    let function = module.functions.get(&fid)?;
    if function.cfg.blocks.is_empty() || function.signature.return_type != IrType::Void {
        return None;
    }
    let parameters = &function.signature.parameters;
    let this = parameters.first()?.reg;
    let own = through_casts(function, BTreeMap::from([(this, this)]));
    let fields = field_addresses(function, &own);
    let handed = through_casts(
        function,
        parameters
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, p)| holds_address(function, p.reg))
            .map(|(k, p)| (p.reg, k))
            .collect(),
    );
    let constants = constants(function);
    let tracked =
        |v: &IrId| own.contains_key(v) || fields.contains_key(v) || handed.contains_key(v);

    let mut stored = BTreeSet::new();
    for block in function.cfg.blocks.values() {
        if block
            .phi_nodes
            .iter()
            .any(|p| p.incoming.iter().any(|(_, v)| tracked(v)))
        {
            return None;
        }
        for inst in &block.instructions {
            match inst {
                IrInstruction::Cast { src, .. }
                | IrInstruction::BitCast { src, .. }
                | IrInstruction::SsaBarrier { src, .. }
                | IrInstruction::Copy { src, .. }
                    if !fields.contains_key(src) => {}
                IrInstruction::GetElementPtr { dest, ptr, .. } if own.contains_key(ptr) => {
                    if !fields.contains_key(dest) {
                        return None;
                    }
                }
                IrInstruction::Load { dest, ptr, .. } if tracked(ptr) => {
                    if reads(function, *dest) {
                        return None;
                    }
                }
                IrInstruction::Store { ptr, value, .. } if fields.contains_key(ptr) => {
                    if let Some(&k) = handed.get(value) {
                        stored.insert(k);
                    } else if !constants.contains_key(value)
                        && (tracked(value) || holds_address(function, *value))
                    {
                        return None;
                    }
                }
                other => {
                    if other.uses().iter().any(tracked) {
                        return None;
                    }
                }
            }
        }
        let read = match &block.terminator {
            IrTerminator::Return { value } => *value,
            other => terminator_read(other),
        };
        if read.is_some_and(|v| tracked(&v)) {
            return None;
        }
    }
    Some(stored)
}

#[cfg(test)]
mod tests {
    use super::REGION_FREE;
    use crate::compilation::{CompilationConfig, CompilationUnit};
    use crate::ir::instructions::IrInstruction;
    use crate::ir::optimization::PassManager;

    /// `released*` functions drop their trees; `kept*` functions must not.
    const SOURCE: &str = "
        class Node {
            public var left:Node;
            public var right:Node;
            public var item:Int;
            public function new(left, right, item) {
                this.left = left;
                this.right = right;
                this.item = item;
            }
            public function check():Int {
                if (left == null) return item;
                return item + left.check() - right.check();
            }
            public function keepLeft():Void Main.held = left;
            public function graft(other:Node):Void left = other;
        }
        class Shared {
            public var left:Shared;
            public var right:Shared;
            public function new(left, right) {
                this.left = left;
                this.right = right;
            }
        }
        class Main {
            public static var held:Node;
            static function grow(item:Int, depth:Int):Node {
                if (depth > 0)
                    return new Node(grow(2 * item - 1, depth - 1), grow(2 * item, depth - 1), item);
                return new Node(null, null, item);
            }
            static function diamond(depth:Int):Shared {
                if (depth > 0) {
                    var one = diamond(depth - 1);
                    return new Shared(one, one);
                }
                return new Shared(null, null);
            }
            static function single(item:Int):Node return new Node(null, null, item);
            static function releasedFold(n:Int):Int {
                var tree = grow(1, n);
                return tree.check() + tree.check();
            }
            static function releasedInLoop(n:Int):Int {
                var sum = 0;
                for (i in 0...n) sum += grow(i, 3).check();
                return sum;
            }
            static function keptChildRead():Int {
                held = grow(2, 3).left;
                return held.item;
            }
            static function keptByMethod():Void grow(3, 3).keepLeft();
            static function keptAfterWrite(other:Node):Int {
                var tree = grow(4, 3);
                tree.graft(other);
                return tree.check();
            }
            static function keptReturned():Node return grow(5, 3);
            static function releasedShared():Int return diamond(2).left == null ? 0 : 1;
            static function keptSingle():Int return single(6).check();
            static function main() {
                Sys.println(releasedFold(3) + releasedInLoop(3) + keptChildRead() + releasedShared() + keptSingle());
                keptByMethod();
                Sys.println(keptAfterWrite(keptReturned()));
            }
        }
    ";

    #[test]
    fn only_trees_nothing_else_can_reach_are_released_whole() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_file(SOURCE, "Main.hx").expect("source");
            unit.lower_to_tast().expect("lowering");
            unit.finalize_mir_references();
            let mut released = std::collections::BTreeMap::new();
            for mut module in unit.take_mir_modules() {
                let _ = PassManager::required_only().run(&mut module);
                let Some(release) = module
                    .extern_functions
                    .values()
                    .find(|f| f.name == REGION_FREE)
                    .map(|f| f.id)
                else {
                    continue;
                };
                for function in module.functions.values() {
                    if !function.name.starts_with("released") && !function.name.starts_with("kept") {
                        continue;
                    }
                    let calls = function
                        .cfg
                        .blocks
                        .values()
                        .flat_map(|b| b.instructions.iter())
                        .filter(|i| {
                            matches!(i, IrInstruction::CallDirect { func_id, .. } if *func_id == release)
                        })
                        .count();
                    released.insert(function.name.clone(), calls > 0);
                }
            }
            for (name, is_released) in &released {
                assert_eq!(*is_released, name.starts_with("released"), "{name}");
            }
            assert_eq!(released.len(), 8, "{released:?}");
        });
        test.expect("test thread").join().expect("test body");
    }
}
