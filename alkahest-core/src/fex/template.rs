//! Template IR (R1): a fixed binary tree of operator slots.
//!
//! A [`Template`] fixes three things: the tree **shape** (which slots are
//! leaves, inner unary nodes and binary nodes), the operator **tables** each
//! slot chooses from, and the dimension `d`. A *candidate* is then an opcode
//! vector `e` (one index per slot into that slot's table) plus a parameter
//! vector `θ`.
//!
//! * A **leaf** slot computes `Σᵢ αᵢ φ(xᵢ) + β` over all `d` coordinates,
//!   with `φ` from the unary table. It is evaluated as one contracted node,
//!   never expanded into `d` DAG nodes. Its parameters are `α₀ … α_{d−1}, β`.
//! * A **many-body leaf** (a template built with [`Template::many_body`],
//!   for `N` particles in `D` dimensions, `d = N·D`, particle-major layout
//!   `x = (x₁, …, x_N)`, `x_m ∈ ℝ^D`) pools one invariant over particles or
//!   pairs: `α Σ_m φ(|x_m|) + β` (`R`), `α Σ_m φ(|x_m|²) + β` (`R2`),
//!   `α Σ_{i<j} φ(r_ij) + β` (`P`) or `α Σ_{i<j} φ(r_ij²) + β` (`P2`), with
//!   `r_ij = |x_i − x_j|` ([`LeafKind`]). One weight is shared by every
//!   particle or pair, so the leaf is invariant under permutations of the
//!   particles and under rotations and reflections (`R`, `R2`), or under the
//!   whole Euclidean group E(D) (`P`, `P2`). Its parameters are `α, β`.
//! * An **inner unary** slot computes `α·op(s) + β` (parameters `α, β`).
//! * A **binary** slot computes `a op b` and has no parameters.
//!
//! Slots are numbered in **in-order** (left subtree, node, right subtree),
//! which is the order the FEX reference implementation [Liang & Yang] uses
//! for its action vectors, so an action vector from that code is an opcode
//! vector here when the tables are [`super::ops::PAPER_UNARY`] /
//! [`super::ops::PAPER_BINARY`]. Parameters are laid out slot by slot in the
//! same order.

use crate::kernel::{ExprId, ExprPool};

use super::error::FexError;
use super::ops::{BinaryOp, UnaryOp};

/// The largest tree accepted, in nodes. Depth-4 binary trees have 31 nodes.
pub const MAX_TEMPLATE_NODES: usize = 127;

/// What a slot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SlotKind {
    /// A leaf `Σᵢ αᵢ φ(xᵢ) + β`.
    Leaf,
    /// An inner unary node `α·op(s) + β`.
    Unary,
    /// A binary node `a op b`.
    Binary,
}

/// What a leaf slot pools over (see the module documentation).
///
/// In a shape specification: `L` ([`LeafKind::Coords`]), `R`, `R2`, `P`,
/// `P2`, `Ps`. The invariant kinds need a particle layout
/// ([`Template::many_body`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum LeafKind {
    /// `Σᵢ αᵢ φ(xᵢ) + β` over all `d` coordinates (`L`).
    Coords,
    /// `α Σ_m φ(|x_m|) + β` over the particles (`R`).
    Radial,
    /// `α Σ_m φ(|x_m|²) + β` over the particles (`R2`).
    RadialSq,
    /// `α Σ_{i<j} φ(|x_i − x_j|) + β` over the pairs (`P`).
    Pair,
    /// `α Σ_{i<j} φ(|x_i − x_j|²) + β` over the pairs (`P2`).
    PairSq,
    /// `α Σ_{i<j} φ(c·|x_i − x_j|) + β` over the pairs, with a fitted inner
    /// scale `c` (`Ps`; parameters `α, β, c`).
    PairScaled,
}

/// Every leaf kind, in a fixed order (indexes per-kind caches).
pub(crate) const ALL_LEAF_KINDS: [LeafKind; 6] = [
    LeafKind::Coords,
    LeafKind::Radial,
    LeafKind::RadialSq,
    LeafKind::Pair,
    LeafKind::PairSq,
    LeafKind::PairScaled,
];

impl LeafKind {
    /// The shape-specification token: `L`, `R`, `R2`, `P`, `P2` or `Ps`.
    pub fn token(self) -> &'static str {
        match self {
            LeafKind::Coords => "L",
            LeafKind::Radial => "R",
            LeafKind::RadialSq => "R2",
            LeafKind::Pair => "P",
            LeafKind::PairSq => "P2",
            LeafKind::PairScaled => "Ps",
        }
    }

    /// Parse a token (`L`, `R`, `R2`, `P`, `P2`, `Ps`, any case).
    pub fn parse(token: &str) -> Option<LeafKind> {
        Some(match token.trim().to_ascii_uppercase().as_str() {
            "L" => LeafKind::Coords,
            "R" => LeafKind::Radial,
            "R2" => LeafKind::RadialSq,
            "P" => LeafKind::Pair,
            "P2" => LeafKind::PairSq,
            "PS" => LeafKind::PairScaled,
            _ => return None,
        })
    }

    /// True for the pooled invariant kinds (everything but `Coords`).
    pub fn is_invariant(self) -> bool {
        self != LeafKind::Coords
    }

    /// True for the pair kinds `P`, `P2`, `Ps`.
    pub fn is_pair(self) -> bool {
        matches!(
            self,
            LeafKind::Pair | LeafKind::PairSq | LeafKind::PairScaled
        )
    }

    /// True when the leaf has an inner scale parameter `c` (`Ps`), stored
    /// after its weight and bias.
    pub fn has_scale(self) -> bool {
        self == LeafKind::PairScaled
    }

    /// True when `φ` is applied to the squared distance (`R2`, `P2`).
    pub fn is_squared(self) -> bool {
        matches!(self, LeafKind::RadialSq | LeafKind::PairSq)
    }

    /// Position in `ALL_LEAF_KINDS`.
    pub(crate) fn index(self) -> usize {
        ALL_LEAF_KINDS
            .iter()
            .position(|&k| k == self)
            .expect("every LeafKind is in ALL_LEAF_KINDS")
    }
}

/// One slot of a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotInfo {
    /// Leaf, inner unary or binary.
    pub kind: SlotKind,
    /// Offset of this slot's parameters in `θ`.
    pub param_offset: usize,
    /// Number of parameters (`d + 1`, `2`, `3` for a scaled leaf, or `0`).
    pub n_params: usize,
}

/// A node of the evaluation plan (post-order: children before parents).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanNode {
    pub(crate) kind: SlotKind,
    /// Slot index (into the opcode vector).
    pub(crate) slot: usize,
    /// Left / only child (plan index), when not a leaf.
    pub(crate) a: usize,
    /// Right child (plan index), for binary nodes.
    pub(crate) b: usize,
    /// Offset of the slot's parameters.
    pub(crate) poff: usize,
    /// What a leaf pools over (`Coords` for non-leaves).
    pub(crate) leaf: LeafKind,
    /// Number of leaf weights before the bias: `d` for `Coords`, `1` for
    /// the invariant kinds (`0` for non-leaves). A scaled leaf's inner
    /// scale follows the bias, at `poff + nw + 1`.
    pub(crate) nw: usize,
}

#[derive(Clone, Debug)]
enum ShapeNode {
    Leaf(LeafKind),
    Unary(Box<ShapeNode>),
    Binary(Box<ShapeNode>, Box<ShapeNode>),
}

impl ShapeNode {
    fn count(&self) -> usize {
        match self {
            ShapeNode::Leaf(_) => 1,
            ShapeNode::Unary(c) => 1 + c.count(),
            ShapeNode::Binary(l, r) => 1 + l.count() + r.count(),
        }
    }

    fn spec(&self, out: &mut String) {
        match self {
            ShapeNode::Leaf(k) => out.push_str(k.token()),
            ShapeNode::Unary(c) => {
                out.push_str("U(");
                c.spec(out);
                out.push(')');
            }
            ShapeNode::Binary(l, r) => {
                out.push_str("B(");
                l.spec(out);
                out.push(',');
                r.spec(out);
                out.push(')');
            }
        }
    }
}

struct ShapeParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl ShapeParser<'_> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn expect(&mut self, c: u8) -> Result<(), FexError> {
        self.skip_ws();
        if self.i < self.s.len() && self.s[self.i] == c {
            self.i += 1;
            Ok(())
        } else {
            Err(FexError::Shape {
                detail: format!("expected '{}' at position {}", c as char, self.i),
            })
        }
    }

    fn node(&mut self, depth: usize) -> Result<ShapeNode, FexError> {
        if depth > MAX_TEMPLATE_NODES {
            return Err(FexError::Shape {
                detail: "nesting too deep".into(),
            });
        }
        self.skip_ws();
        let c = self.s.get(self.i).copied().ok_or_else(|| FexError::Shape {
            detail: "unexpected end of specification".into(),
        })?;
        self.i += 1;
        match c.to_ascii_uppercase() {
            b'L' => Ok(ShapeNode::Leaf(LeafKind::Coords)),
            b'R' | b'P' => {
                let sq = self.s.get(self.i) == Some(&b'2');
                if sq {
                    self.i += 1;
                }
                let scaled = c.to_ascii_uppercase() == b'P'
                    && !sq
                    && matches!(self.s.get(self.i), Some(b's' | b'S'));
                if scaled {
                    self.i += 1;
                    return Ok(ShapeNode::Leaf(LeafKind::PairScaled));
                }
                Ok(ShapeNode::Leaf(match (c.to_ascii_uppercase(), sq) {
                    (b'R', false) => LeafKind::Radial,
                    (b'R', true) => LeafKind::RadialSq,
                    (_, false) => LeafKind::Pair,
                    (_, true) => LeafKind::PairSq,
                }))
            }
            b'U' => {
                self.expect(b'(')?;
                let child = self.node(depth + 1)?;
                self.expect(b')')?;
                Ok(ShapeNode::Unary(Box::new(child)))
            }
            b'B' => {
                self.expect(b'(')?;
                let l = self.node(depth + 1)?;
                self.expect(b',')?;
                let r = self.node(depth + 1)?;
                self.expect(b')')?;
                Ok(ShapeNode::Binary(Box::new(l), Box::new(r)))
            }
            other => Err(FexError::Shape {
                detail: format!(
                    "unexpected '{}' at position {}; use L, R, R2, P, P2, Ps, U(..) or B(..,..)",
                    other as char,
                    self.i - 1
                ),
            }),
        }
    }
}

/// Expand a preset name into a shape specification, or return the input.
///
/// Presets mirror the reference implementation's `--tree` choices:
/// `depth1 = B(L,L)`, `depth2_sub = U(B(L,L))`, `depth2_rml = B(U(L),U(L))`,
/// `depth2 = B(U(B(L,L)),U(B(L,L)))`, and `depth3` (two more levels).
pub fn shape_preset(name: &str) -> Option<&'static str> {
    Some(match name.trim() {
        "depth1" => "B(L,L)",
        "depth2_sub" => "U(B(L,L))",
        "depth2_rml" => "B(U(L),U(L))",
        "depth2_rmu" => "B(U(B(L,L)),B(L,L))",
        "depth2_rmu2" => "B(U(B(L,L)),U(L))",
        "depth2" => "B(U(B(L,L)),U(B(L,L)))",
        "depth3" => "B(U(B(U(B(L,L)),U(B(L,L)))),U(B(U(B(L,L)),U(B(L,L)))))",
        _ => return None,
    })
}

/// A FEX template: tree shape, operator tables and dimension.
#[derive(Clone, Debug)]
pub struct Template {
    spec: String,
    dim: usize,
    unary: Vec<UnaryOp>,
    binary: Vec<BinaryOp>,
    slots: Vec<SlotInfo>,
    pub(crate) plan: Vec<PlanNode>,
    n_params: usize,
    /// `(N, D)` for a many-body template.
    particles: Option<(usize, usize)>,
    /// The leaf kind of each slot (`None` for inner slots).
    slot_leaf: Vec<Option<LeafKind>>,
}

impl Template {
    /// Build a template from a shape specification (or preset name), the
    /// unary and binary tables, and the dimension `d ≥ 1`.
    pub fn new(
        shape: &str,
        unary: &[UnaryOp],
        binary: &[BinaryOp],
        dim: usize,
    ) -> Result<Template, FexError> {
        Template::build(shape, unary, binary, dim, None)
    }

    /// A many-body template for `n_particles` particles in `particle_dim`
    /// dimensions: `d = N·D` coordinates in particle-major order
    /// (`x[m·D + a]` is coordinate `a` of particle `m`). The shape may use
    /// the invariant leaves `R`, `R2`, `P`, `P2` ([`LeafKind`]) as well as
    /// `L`.
    pub fn many_body(
        shape: &str,
        unary: &[UnaryOp],
        binary: &[BinaryOp],
        n_particles: usize,
        particle_dim: usize,
    ) -> Result<Template, FexError> {
        if n_particles == 0 || particle_dim == 0 {
            return Err(FexError::Dimension {
                detail: format!(
                    "a many-body template needs at least one particle and one dimension, got N = {n_particles}, D = {particle_dim}"
                ),
            });
        }
        let dim = n_particles
            .checked_mul(particle_dim)
            .ok_or_else(|| FexError::Dimension {
                detail: "N·D overflows".into(),
            })?;
        Template::build(shape, unary, binary, dim, Some((n_particles, particle_dim)))
    }

    /// [`Template::many_body`] with operator names.
    pub fn many_body_from_names(
        shape: &str,
        unary: &[&str],
        binary: &[&str],
        n_particles: usize,
        particle_dim: usize,
    ) -> Result<Template, FexError> {
        let u = unary
            .iter()
            .map(|s| UnaryOp::parse(s))
            .collect::<Result<Vec<_>, _>>()?;
        let b = binary
            .iter()
            .map(|s| BinaryOp::parse(s))
            .collect::<Result<Vec<_>, _>>()?;
        Template::many_body(shape, &u, &b, n_particles, particle_dim)
    }

    fn build(
        shape: &str,
        unary: &[UnaryOp],
        binary: &[BinaryOp],
        dim: usize,
        particles: Option<(usize, usize)>,
    ) -> Result<Template, FexError> {
        let text = shape_preset(shape).unwrap_or(shape);
        let mut p = ShapeParser {
            s: text.as_bytes(),
            i: 0,
        };
        let root = p.node(0)?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err(FexError::Shape {
                detail: format!("trailing input at position {}", p.i),
            });
        }
        if root.count() > MAX_TEMPLATE_NODES {
            return Err(FexError::Shape {
                detail: format!(
                    "{} nodes is more than the {MAX_TEMPLATE_NODES} supported",
                    root.count()
                ),
            });
        }
        if dim == 0 {
            return Err(FexError::Dimension {
                detail: "dim must be at least 1".into(),
            });
        }
        if unary.is_empty() {
            return Err(FexError::Shape {
                detail: "the unary table is empty".into(),
            });
        }
        let mut has_binary = false;
        let mut has_invariant = false;
        fn scan(n: &ShapeNode, b: &mut bool, inv: &mut bool) {
            match n {
                ShapeNode::Leaf(k) => *inv |= k.is_invariant(),
                ShapeNode::Unary(c) => scan(c, b, inv),
                ShapeNode::Binary(l, r) => {
                    *b = true;
                    scan(l, b, inv);
                    scan(r, b, inv);
                }
            }
        }
        scan(&root, &mut has_binary, &mut has_invariant);
        if has_invariant && particles.is_none() {
            return Err(FexError::Shape {
                detail: "the invariant leaves R, R2, P, P2, Ps need a particle layout; build the template with many_body (particles = (N, D))".into(),
            });
        }
        if has_binary && binary.is_empty() {
            return Err(FexError::Shape {
                detail: "the shape has binary slots but the binary table is empty".into(),
            });
        }

        // Slot numbering: in-order. Parameters follow slot order.
        let mut kinds: Vec<SlotKind> = Vec::new();
        let mut slot_leaf: Vec<Option<LeafKind>> = Vec::new();
        fn inorder(n: &ShapeNode, kinds: &mut Vec<SlotKind>, lk: &mut Vec<Option<LeafKind>>) {
            match n {
                ShapeNode::Leaf(k) => {
                    kinds.push(SlotKind::Leaf);
                    lk.push(Some(*k));
                }
                ShapeNode::Unary(c) => {
                    inorder(c, kinds, lk);
                    kinds.push(SlotKind::Unary);
                    lk.push(None);
                }
                ShapeNode::Binary(l, r) => {
                    inorder(l, kinds, lk);
                    kinds.push(SlotKind::Binary);
                    lk.push(None);
                    inorder(r, kinds, lk);
                }
            }
        }
        inorder(&root, &mut kinds, &mut slot_leaf);
        let n_weights = |lk: Option<LeafKind>| match lk {
            Some(LeafKind::Coords) => dim,
            Some(_) => 1,
            None => 0,
        };
        let mut slots = Vec::with_capacity(kinds.len());
        let mut off = 0;
        for (s, &k) in kinds.iter().enumerate() {
            let n = match k {
                SlotKind::Leaf => {
                    n_weights(slot_leaf[s])
                        + 1
                        + usize::from(slot_leaf[s].is_some_and(|k| k.has_scale()))
                }
                SlotKind::Unary => 2,
                SlotKind::Binary => 0,
            };
            slots.push(SlotInfo {
                kind: k,
                param_offset: off,
                n_params: n,
            });
            off += n;
        }

        // Plan: post-order, recording each node's in-order slot number.
        let mut plan: Vec<PlanNode> = Vec::with_capacity(kinds.len());
        let mut next_slot = 0usize;
        fn build(
            n: &ShapeNode,
            plan: &mut Vec<PlanNode>,
            next_slot: &mut usize,
            slots: &[SlotInfo],
        ) -> usize {
            match n {
                ShapeNode::Leaf(k) => {
                    let slot = *next_slot;
                    *next_slot += 1;
                    plan.push(PlanNode {
                        kind: SlotKind::Leaf,
                        slot,
                        a: usize::MAX,
                        b: usize::MAX,
                        poff: slots[slot].param_offset,
                        leaf: *k,
                        nw: slots[slot].n_params - 1 - usize::from(k.has_scale()),
                    });
                    plan.len() - 1
                }
                ShapeNode::Unary(c) => {
                    let a = build(c, plan, next_slot, slots);
                    let slot = *next_slot;
                    *next_slot += 1;
                    plan.push(PlanNode {
                        kind: SlotKind::Unary,
                        slot,
                        a,
                        b: usize::MAX,
                        poff: slots[slot].param_offset,
                        leaf: LeafKind::Coords,
                        nw: 0,
                    });
                    plan.len() - 1
                }
                ShapeNode::Binary(l, r) => {
                    let a = build(l, plan, next_slot, slots);
                    let slot = *next_slot;
                    *next_slot += 1;
                    let b = build(r, plan, next_slot, slots);
                    plan.push(PlanNode {
                        kind: SlotKind::Binary,
                        slot,
                        a,
                        b,
                        poff: slots[slot].param_offset,
                        leaf: LeafKind::Coords,
                        nw: 0,
                    });
                    plan.len() - 1
                }
            }
        }
        build(&root, &mut plan, &mut next_slot, &slots);

        let mut spec = String::new();
        root.spec(&mut spec);
        Ok(Template {
            spec,
            dim,
            unary: unary.to_vec(),
            binary: binary.to_vec(),
            slots,
            plan,
            n_params: off,
            particles,
            slot_leaf,
        })
    }

    /// [`Template::new`] with operator names (`"sin"`, `"+"`, …).
    pub fn from_names(
        shape: &str,
        unary: &[&str],
        binary: &[&str],
        dim: usize,
    ) -> Result<Template, FexError> {
        let u = unary
            .iter()
            .map(|s| UnaryOp::parse(s))
            .collect::<Result<Vec<_>, _>>()?;
        let b = binary
            .iter()
            .map(|s| BinaryOp::parse(s))
            .collect::<Result<Vec<_>, _>>()?;
        Template::new(shape, &u, &b, dim)
    }

    /// The canonical shape specification, e.g. `"U(B(L,L))"`.
    pub fn shape(&self) -> &str {
        &self.spec
    }

    /// The dimension `d` (number of coordinates each leaf sums over).
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// `(N, D)` for a many-body template ([`Template::many_body`]).
    pub fn particles(&self) -> Option<(usize, usize)> {
        self.particles
    }

    /// What leaf slot `slot` pools over (`None` for inner slots or an
    /// out-of-range index).
    pub fn leaf_kind(&self, slot: usize) -> Option<LeafKind> {
        self.slot_leaf.get(slot).copied().flatten()
    }

    /// True when some leaf is a pooled invariant (`R`, `R2`, `P`, `P2`).
    pub fn has_invariant_leaves(&self) -> bool {
        self.slot_leaf.iter().flatten().any(|k| k.is_invariant())
    }

    /// The unary table.
    pub fn unary_table(&self) -> &[UnaryOp] {
        &self.unary
    }

    /// The binary table.
    pub fn binary_table(&self) -> &[BinaryOp] {
        &self.binary
    }

    /// The slots, in opcode-vector order.
    pub fn slots(&self) -> &[SlotInfo] {
        &self.slots
    }

    /// Number of slots (length of an opcode vector).
    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    /// Number of parameters (length of `θ`).
    pub fn n_params(&self) -> usize {
        self.n_params
    }

    /// Size of each slot's table, in slot order (what a controller samples
    /// from).
    pub fn slot_arities(&self) -> Vec<usize> {
        self.slots
            .iter()
            .map(|s| match s.kind {
                SlotKind::Binary => self.binary.len(),
                _ => self.unary.len(),
            })
            .collect()
    }

    /// Number of distinct opcode vectors.
    pub fn n_skeletons(&self) -> u128 {
        self.slot_arities()
            .iter()
            .fold(1u128, |acc, &k| acc.saturating_mul(k as u128))
    }

    /// Check an opcode vector against the slot tables.
    pub fn check_opcodes(&self, e: &[usize]) -> Result<(), FexError> {
        if e.len() != self.slots.len() {
            return Err(FexError::Opcode {
                detail: format!(
                    "{} opcodes for a template with {} slots",
                    e.len(),
                    self.slots.len()
                ),
            });
        }
        for (i, (&op, s)) in e.iter().zip(&self.slots).enumerate() {
            let n = match s.kind {
                SlotKind::Binary => self.binary.len(),
                _ => self.unary.len(),
            };
            if op >= n {
                return Err(FexError::Opcode {
                    detail: format!("slot {i} has opcode {op}, its table has {n} entries"),
                });
            }
        }
        Ok(())
    }

    pub(crate) fn check_params(&self, theta: &[f64]) -> Result<(), FexError> {
        if theta.len() != self.n_params {
            return Err(FexError::Params {
                expected: self.n_params,
                got: theta.len(),
            });
        }
        Ok(())
    }

    /// The unary operator a unary or leaf slot holds under `e`.
    pub(crate) fn unary_at(&self, e: &[usize], slot: usize) -> UnaryOp {
        self.unary[e[slot]]
    }

    /// The binary operator a binary slot holds under `e`.
    pub(crate) fn binary_at(&self, e: &[usize], slot: usize) -> BinaryOp {
        self.binary[e[slot]]
    }

    /// A human-readable rendering of the skeleton, e.g.
    /// `"id(L[sq] + L[0])"`.
    pub fn describe(&self, e: &[usize]) -> Result<String, FexError> {
        self.check_opcodes(e)?;
        fn go(t: &Template, e: &[usize], k: usize, out: &mut String) {
            let n = t.plan[k];
            match n.kind {
                SlotKind::Leaf => {
                    out.push_str(n.leaf.token());
                    out.push('[');
                    out.push_str(t.unary_at(e, n.slot).name());
                    out.push(']');
                }
                SlotKind::Unary => {
                    out.push_str(t.unary_at(e, n.slot).name());
                    out.push('(');
                    go(t, e, n.a, out);
                    out.push(')');
                }
                SlotKind::Binary => {
                    out.push('(');
                    go(t, e, n.a, out);
                    out.push(' ');
                    out.push_str(t.binary_at(e, n.slot).name());
                    out.push(' ');
                    go(t, e, n.b, out);
                    out.push(')');
                }
            }
        }
        let mut s = String::new();
        go(self, e, self.plan.len() - 1, &mut s);
        Ok(s)
    }

    /// The candidate `(e, θ)` as an Alkahest expression in `coords`
    /// (`coords.len() == d`), with each parameter a float.
    ///
    /// Leaf weights that are exactly `0.0` are left out (they contribute
    /// nothing); everything else is kept, so the expression evaluates to the
    /// same value as the fused evaluator up to rounding.
    pub fn instantiate(
        &self,
        e: &[usize],
        theta: &[f64],
        coords: &[ExprId],
        pool: &ExprPool,
    ) -> Result<ExprId, FexError> {
        self.check_params(theta)?;
        let params: Vec<Option<ExprId>> = theta
            .iter()
            .map(|&v| {
                if v == 0.0 {
                    None
                } else {
                    Some(pool.float(v, 53))
                }
            })
            .collect();
        self.instantiate_impl(e, &params, coords, pool)
    }

    /// The skeleton `e` as an expression whose parameters are the given
    /// expressions (typically fresh symbols), one per entry of `θ`.
    pub fn instantiate_with(
        &self,
        e: &[usize],
        params: &[ExprId],
        coords: &[ExprId],
        pool: &ExprPool,
    ) -> Result<ExprId, FexError> {
        if params.len() != self.n_params {
            return Err(FexError::Params {
                expected: self.n_params,
                got: params.len(),
            });
        }
        let p: Vec<Option<ExprId>> = params.iter().map(|&x| Some(x)).collect();
        self.instantiate_impl(e, &p, coords, pool)
    }

    fn instantiate_impl(
        &self,
        e: &[usize],
        params: &[Option<ExprId>],
        coords: &[ExprId],
        pool: &ExprPool,
    ) -> Result<ExprId, FexError> {
        self.check_opcodes(e)?;
        if coords.len() != self.dim {
            return Err(FexError::Dimension {
                detail: format!(
                    "{} coordinates for a template of dimension {}",
                    coords.len(),
                    self.dim
                ),
            });
        }
        let zero = pool.integer(0);
        let p = |k: usize| params[k].unwrap_or(zero);
        let mut vals: Vec<ExprId> = Vec::with_capacity(self.plan.len());
        for n in &self.plan {
            let v = match n.kind {
                SlotKind::Leaf if n.leaf.is_invariant() => {
                    let phi = self.unary_at(e, n.slot);
                    let mut terms = Vec::with_capacity(2);
                    if let Some(w) = params[n.poff] {
                        // `Ps`: φ(c·r), the inner scale after the bias
                        let scale = n.leaf.has_scale().then(|| p(n.poff + 2));
                        let pooled: Vec<ExprId> = self
                            .invariant_args(n.leaf, coords, pool)
                            .into_iter()
                            .map(|a| {
                                let a = match scale {
                                    Some(c) => pool.mul(vec![c, a]),
                                    None => a,
                                };
                                phi.apply_expr(a, pool)
                            })
                            .collect();
                        let s = match pooled.len() {
                            0 => zero,
                            1 => pooled[0],
                            _ => pool.add(pooled),
                        };
                        terms.push(pool.mul(vec![w, s]));
                    }
                    if let Some(b) = params[n.poff + 1] {
                        terms.push(b);
                    }
                    match terms.len() {
                        0 => zero,
                        1 => terms[0],
                        _ => pool.add(terms),
                    }
                }
                SlotKind::Leaf => {
                    let phi = self.unary_at(e, n.slot);
                    let mut terms = Vec::with_capacity(self.dim + 1);
                    for (i, &x) in coords.iter().enumerate() {
                        if let Some(w) = params[n.poff + i] {
                            terms.push(pool.mul(vec![w, phi.apply_expr(x, pool)]));
                        }
                    }
                    if let Some(b) = params[n.poff + self.dim] {
                        terms.push(b);
                    }
                    match terms.len() {
                        0 => zero,
                        1 => terms[0],
                        _ => pool.add(terms),
                    }
                }
                SlotKind::Unary => {
                    let op = self.unary_at(e, n.slot);
                    let inner = op.apply_expr(vals[n.a], pool);
                    pool.add(vec![pool.mul(vec![p(n.poff), inner]), p(n.poff + 1)])
                }
                SlotKind::Binary => {
                    let op = self.binary_at(e, n.slot);
                    op.apply_expr(vals[n.a], vals[n.b], pool)
                }
            };
            vals.push(v);
        }
        Ok(*vals.last().expect("a template has at least one node"))
    }

    /// The pooled invariants of a many-body leaf as expressions in
    /// `coords`: `|x_m|` (written `(Σ_a x_{m,a}²)^{1/2}`) or `|x_m|²` per
    /// particle; `r_ij` or `r_ij²` per pair `i < j`, pairs in lexicographic
    /// order. Empty for `Coords` or a template without a particle layout.
    pub fn invariant_args(
        &self,
        kind: LeafKind,
        coords: &[ExprId],
        pool: &ExprPool,
    ) -> Vec<ExprId> {
        let Some((np, pd)) = self.particles else {
            return Vec::new();
        };
        if coords.len() != np * pd {
            return Vec::new();
        }
        let two = pool.integer(2);
        let half = pool.rational(1, 2);
        let sq_norm = |parts: Vec<ExprId>| -> ExprId {
            let sq: Vec<ExprId> = parts.into_iter().map(|p| pool.pow(p, two)).collect();
            if sq.len() == 1 {
                sq[0]
            } else {
                pool.add(sq)
            }
        };
        let finish = |s: ExprId| -> ExprId {
            if kind.is_squared() {
                s
            } else {
                pool.pow(s, half)
            }
        };
        let mut out = Vec::new();
        match kind {
            LeafKind::Coords => {}
            LeafKind::Radial | LeafKind::RadialSq => {
                for m in 0..np {
                    out.push(finish(sq_norm(coords[m * pd..(m + 1) * pd].to_vec())));
                }
            }
            LeafKind::Pair | LeafKind::PairSq | LeafKind::PairScaled => {
                let neg = pool.integer(-1);
                for i in 0..np {
                    for j in i + 1..np {
                        let parts = (0..pd)
                            .map(|a| {
                                pool.add(vec![
                                    coords[i * pd + a],
                                    pool.mul(vec![neg, coords[j * pd + a]]),
                                ])
                            })
                            .collect();
                        out.push(finish(sq_norm(parts)));
                    }
                }
            }
        }
        out
    }
}
