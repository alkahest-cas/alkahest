//! Phase 18 — Acausal component modelling.
//!
//! Models physical systems as networks of *components* connected through
//! *ports*.  Each port has a *potential* (across) variable and a *flow*
//! (through) variable, the flow counted positive *into* the component.
//!
//! Connected ports form *nodes* (the connected components of the graph whose
//! edges are the `connect` calls).  For a node of `k` ports, `flatten` emits
//!
//! - **Potential continuity**: `k − 1` equations equating the potentials;
//! - **Flow balance**: one equation `Σ flows = 0` (Kirchhoff's current law /
//!   Newton's third law for force);
//!
//! and a port of a component that is connected to nothing gets `flow = 0`
//! (an open terminal).  The two-terminal components below also conserve
//! their flow (`p.i + n.i = 0`), so a circuit with one [`ground`] reference
//! flattens to a square DAE.
//!
//! After all components and connections are specified, `flatten` collects all
//! equations into a single `DAE` ready for the Pantelides analyser (Phase 17).
//!
//! # Example (resistor-capacitor circuit)
//!
//! ```text
//! Resistor:  R1.p.v − R1.n.v = R · R1.p.i,   R1.p.i + R1.n.i = 0
//! Capacitor: C · dvc/dt = C1.p.i,            C1.p.i + C1.n.i = 0
//! node {R1.n, C1.p}  →  R1.n.v = C1.p.v,    R1.n.i + C1.p.i = 0
//! ```

use crate::dae::DAE;
use crate::kernel::{Domain, ExprId, ExprPool};

// ---------------------------------------------------------------------------
// Port
// ---------------------------------------------------------------------------

/// A connection port with a *potential* (across) and a *flow* (through) variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Port {
    /// Name of this port (for diagnostics)
    pub name: String,
    /// Potential (voltage, pressure, temperature, …)
    pub potential: ExprId,
    /// Flow (current, mass flow, heat flux, …)
    pub flow: ExprId,
}

impl Port {
    /// Create a new port, allocating fresh symbolic variables in `pool`.
    pub fn new(name: &str, pool: &ExprPool) -> Self {
        let potential = pool.symbol(format!("{name}.v"), Domain::Real);
        let flow = pool.symbol(format!("{name}.i"), Domain::Real);
        Port {
            name: name.to_string(),
            potential,
            flow,
        }
    }
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

/// A physical component with named ports and internal constitutive equations.
#[derive(Clone, Debug)]
pub struct Component {
    /// Component name (for diagnostics)
    pub name: String,
    /// External connection ports
    pub ports: Vec<Port>,
    /// Internal (constitutive) equations in the form `expr = 0`
    pub equations: Vec<ExprId>,
    /// Internal variables not exposed as ports
    pub internal_vars: Vec<ExprId>,
    /// Derivative symbols for internal differential variables
    pub internal_derivs: Vec<ExprId>,
}

impl Component {
    /// Create a new empty component.
    pub fn new(name: &str) -> Self {
        Component {
            name: name.to_string(),
            ports: vec![],
            equations: vec![],
            internal_vars: vec![],
            internal_derivs: vec![],
        }
    }

    /// Add a port to this component.
    pub fn add_port(mut self, port: Port) -> Self {
        self.ports.push(port);
        self
    }

    /// Add a constitutive equation (implicit form `expr = 0`).
    pub fn add_equation(mut self, eq: ExprId) -> Self {
        self.equations.push(eq);
        self
    }

    /// Add an internal variable with its derivative symbol.
    pub fn add_internal_var(mut self, var: ExprId, deriv: ExprId) -> Self {
        self.internal_vars.push(var);
        self.internal_derivs.push(deriv);
        self
    }

    /// Get a port by name.
    pub fn port(&self, name: &str) -> Option<&Port> {
        self.ports.iter().find(|p| p.name == name)
    }
}

// ---------------------------------------------------------------------------
// System builder
// ---------------------------------------------------------------------------

/// A connection between two ports (equality of potentials, zero-sum of flows).
#[derive(Clone, Debug)]
struct Connection {
    port_a: Port,
    port_b: Port,
}

/// A network of components and their connections.
///
/// The potentials of a circuit are fixed only up to a common constant unless
/// one node is tied to a [`ground`] reference; without one the flattened DAE
/// is square but singular.
#[derive(Clone, Debug, Default)]
pub struct System {
    components: Vec<Component>,
    connections: Vec<Connection>,
}

impl System {
    pub fn new() -> Self {
        System::default()
    }

    /// Add a component to the system.
    pub fn add_component(&mut self, component: Component) {
        self.components.push(component);
    }

    /// Connect port `a` to port `b`, putting them in the same node.
    ///
    /// Connections are transitive: `connect(a, b)` and `connect(b, c)` make
    /// one node `{a, b, c}` with `a.potential = b.potential = c.potential` and
    /// `a.flow + b.flow + c.flow = 0` (see [`System::flatten`]).
    pub fn connect(&mut self, port_a: &Port, port_b: &Port) {
        self.connections.push(Connection {
            port_a: port_a.clone(),
            port_b: port_b.clone(),
        });
    }

    /// Flatten all component equations and connection equations into a single `DAE`.
    ///
    /// All port and internal variables become DAE variables.
    /// Derivative symbols are generated with the `d{name}/dt` convention.
    ///
    /// Equations, in order: every component's constitutive equations; then,
    /// for each node of `k` connected ports (in order of first connection),
    /// `k − 1` potential equalities and one flow sum; then `flow = 0` for each
    /// port of a component that is connected to nothing.
    pub fn flatten(&self, time_var: ExprId, pool: &ExprPool) -> DAE {
        let mut equations: Vec<ExprId> = Vec::new();
        let mut variables: Vec<ExprId> = Vec::new();
        let mut derivatives: Vec<ExprId> = Vec::new();

        // Collect all component equations and variables
        for comp in &self.components {
            equations.extend_from_slice(&comp.equations);

            // Port variables
            for port in &comp.ports {
                add_var_if_new(port.potential, pool, &mut variables, &mut derivatives);
                add_var_if_new(port.flow, pool, &mut variables, &mut derivatives);
            }

            // Internal variables (with their explicit derivative symbols)
            for (&var, &deriv) in comp.internal_vars.iter().zip(comp.internal_derivs.iter()) {
                if !variables.contains(&var) {
                    variables.push(var);
                    derivatives.push(deriv);
                }
            }
        }

        // Nodes: union-find over the connected ports.
        let mut ports: Vec<&Port> = Vec::new();
        let mut edges = Vec::with_capacity(self.connections.len());
        for conn in &self.connections {
            let mut ends = [0usize; 2];
            for (end, port) in ends.iter_mut().zip([&conn.port_a, &conn.port_b]) {
                let key = (port.potential, port.flow);
                *end = match ports.iter().position(|q| (q.potential, q.flow) == key) {
                    Some(i) => i,
                    None => {
                        ports.push(port);
                        ports.len() - 1
                    }
                };
            }
            edges.push((ends[0], ends[1]));
        }
        let mut parent: Vec<usize> = (0..ports.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (a, b) in edges {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                // Keep the earlier port as the root: nodes come out in order
                // of first connection.
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
        let mut nodes: Vec<Vec<usize>> = Vec::new();
        let mut node_of_root: Vec<Option<usize>> = vec![None; ports.len()];
        for i in 0..ports.len() {
            let r = find(&mut parent, i);
            let n = *node_of_root[r].get_or_insert_with(|| {
                nodes.push(Vec::new());
                nodes.len() - 1
            });
            nodes[n].push(i);
        }

        let neg_one = pool.integer(-1_i32);
        for node in &nodes {
            for port in node.iter().map(|&i| ports[i]) {
                // A connected port of a component never added still needs
                // its unknowns.
                add_var_if_new(port.potential, pool, &mut variables, &mut derivatives);
                add_var_if_new(port.flow, pool, &mut variables, &mut derivatives);
            }
            let first = ports[node[0]];
            for &j in &node[1..] {
                // potential_first - potential_j = 0
                let neg_j = pool.mul(vec![neg_one, ports[j].potential]);
                equations.push(pool.add(vec![first.potential, neg_j]));
            }
            // Σ flow = 0
            equations.push(pool.add(node.iter().map(|&i| ports[i].flow).collect()));
        }

        // Open terminals carry no flow.
        for comp in &self.components {
            for port in &comp.ports {
                let key = (port.potential, port.flow);
                if !ports.iter().any(|q| (q.potential, q.flow) == key) {
                    equations.push(port.flow);
                }
            }
        }

        DAE::new(equations, variables, derivatives, time_var)
    }
}

/// Add `var` to `variables` if not already present, creating a derivative symbol.
fn add_var_if_new(
    var: ExprId,
    pool: &ExprPool,
    variables: &mut Vec<ExprId>,
    derivatives: &mut Vec<ExprId>,
) {
    if variables.contains(&var) {
        return;
    }
    let deriv_name = pool.with(var, |d| match d {
        crate::kernel::ExprData::Symbol { name, .. } => format!("d{name}/dt"),
        _ => "d?/dt".to_string(),
    });
    let deriv = pool.symbol(&deriv_name, Domain::Real);
    variables.push(var);
    derivatives.push(deriv);
}

// ---------------------------------------------------------------------------
// Convenience constructors for standard components
// ---------------------------------------------------------------------------

/// `p.flow + n.flow = 0`: what flows into a two-terminal component at `p`
/// flows out at `n`.
fn flow_conservation(port_p: &Port, port_n: &Port, pool: &ExprPool) -> ExprId {
    pool.add(vec![port_p.flow, port_n.flow])
}

/// Create a ground (reference) node: one port `{name}.p` with
/// `potential = 0` and an unconstrained flow.
///
/// Connect it to one node of a circuit to fix the potentials, which are
/// otherwise determined only up to a common constant.
pub fn ground(name: &str, pool: &ExprPool) -> Component {
    let port = Port::new(&format!("{name}.p"), pool);
    let eq = port.potential;
    Component::new(name).add_port(port).add_equation(eq)
}

/// Create a linear resistor: `v - R*i = 0` and `p.i + n.i = 0`
pub fn resistor(name: &str, resistance: ExprId, pool: &ExprPool) -> Component {
    let port_p = Port::new(&format!("{name}.p"), pool);
    let port_n = Port::new(&format!("{name}.n"), pool);

    // Voltage across: v = port_p.v - port_n.v
    let v = pool.add(vec![
        port_p.potential,
        pool.mul(vec![pool.integer(-1_i32), port_n.potential]),
    ]);
    // Current: i = port_p.i  (positive into component)
    let i = port_p.flow;

    // Ohm's law: v - R*i = 0
    let ri = pool.mul(vec![resistance, i]);
    let eq = pool.add(vec![v, pool.mul(vec![pool.integer(-1_i32), ri])]);

    let through = flow_conservation(&port_p, &port_n, pool);
    Component::new(name)
        .add_port(port_p)
        .add_port(port_n)
        .add_equation(eq)
        .add_equation(through)
}

/// Create a capacitor: `C * dv/dt - i = 0`, `v = p.v - n.v` and `p.i + n.i = 0`
pub fn capacitor(name: &str, capacitance: ExprId, pool: &ExprPool) -> Component {
    let port_p = Port::new(&format!("{name}.p"), pool);
    let port_n = Port::new(&format!("{name}.n"), pool);

    // Voltage across: v = port_p.v - port_n.v
    let v_name = format!("{name}.vc");
    let v = pool.symbol(&v_name, Domain::Real);
    let dv_name = format!("d{v_name}/dt");
    let dv = pool.symbol(&dv_name, Domain::Real);

    // Constitutive: C*dv/dt - i = 0
    let i = port_p.flow;
    let c_dv = pool.mul(vec![capacitance, dv]);
    let eq = pool.add(vec![c_dv, pool.mul(vec![pool.integer(-1_i32), i])]);

    let through = flow_conservation(&port_p, &port_n, pool);

    // Voltage definition: v - (port_p.potential - port_n.potential) = 0
    let neg_vn = pool.mul(vec![pool.integer(-1_i32), port_n.potential]);
    let v_def = pool.add(vec![
        v,
        pool.mul(vec![
            pool.integer(-1_i32),
            pool.add(vec![port_p.potential, neg_vn]),
        ]),
    ]);

    Component::new(name)
        .add_port(port_p)
        .add_port(port_n)
        .add_equation(eq)
        .add_equation(v_def)
        .add_equation(through)
        .add_internal_var(v, dv)
}

/// Create an ideal voltage source: `port_p.potential - port_n.potential - V = 0`
/// and `p.i + n.i = 0`
pub fn voltage_source(name: &str, voltage: ExprId, pool: &ExprPool) -> Component {
    let port_p = Port::new(&format!("{name}.p"), pool);
    let port_n = Port::new(&format!("{name}.n"), pool);

    let neg_v = pool.mul(vec![pool.integer(-1_i32), port_n.potential]);
    let diff_v = pool.add(vec![port_p.potential, neg_v]);
    let neg_voltage = pool.mul(vec![pool.integer(-1_i32), voltage]);
    let eq = pool.add(vec![diff_v, neg_voltage]);

    let through = flow_conservation(&port_p, &port_n, pool);
    Component::new(name)
        .add_port(port_p)
        .add_port(port_n)
        .add_equation(eq)
        .add_equation(through)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::ExprPool;

    fn p() -> ExprPool {
        ExprPool::new()
    }

    #[test]
    fn port_creation() {
        let pool = p();
        let port = Port::new("pin1", &pool);
        assert_eq!(port.name, "pin1");
        // Variables are distinct
        assert_ne!(port.potential, port.flow);
    }

    #[test]
    fn resistor_has_two_equations() {
        let pool = p();
        let r_val = pool.symbol("R", crate::kernel::Domain::Real);
        let comp = resistor("R1", r_val, &pool);
        // Ohm's law and p.i + n.i = 0.
        assert_eq!(comp.equations.len(), 2);
        let (pi, ni) = (comp.ports[0].flow, comp.ports[1].flow);
        assert!(comp.equations.contains(&pool.add(vec![pi, ni])));
        assert_eq!(comp.ports.len(), 2);
    }

    #[test]
    fn capacitor_has_three_equations() {
        let pool = p();
        let c_val = pool.symbol("C", crate::kernel::Domain::Real);
        let comp = capacitor("C1", c_val, &pool);
        // C·dv/dt = i, the voltage definition, and p.i + n.i = 0.
        assert_eq!(comp.equations.len(), 3);
        assert_eq!(comp.internal_vars.len(), 1);
    }

    #[test]
    fn system_flatten_rc_circuit() {
        // Simple RC: source → resistor → capacitor → ground
        let pool = p();
        let r_val = pool.symbol("R", crate::kernel::Domain::Real);
        let c_val = pool.symbol("C", crate::kernel::Domain::Real);
        let v_src = pool.symbol("Vs", crate::kernel::Domain::Real);
        let t = pool.symbol("t", crate::kernel::Domain::Real);

        let res = resistor("R1", r_val, &pool);
        let cap = capacitor("C1", c_val, &pool);
        let src = voltage_source("V1", v_src, &pool);

        let src_p = src.port("V1.p").unwrap().clone();
        let src_n = src.port("V1.n").unwrap().clone();
        let res_p = res.port("R1.p").unwrap().clone();
        let res_n = res.port("R1.n").unwrap().clone();
        let cap_p = cap.port("C1.p").unwrap().clone();
        let cap_n = cap.port("C1.n").unwrap().clone();

        let mut sys = System::new();
        sys.add_component(src);
        sys.add_component(res);
        sys.add_component(cap);
        sys.connect(&src_p, &res_p);
        sys.connect(&res_n, &cap_p);
        sys.connect(&cap_n, &src_n);

        let dae = sys.flatten(t, &pool);
        // Components 2 + 2 + 3, three two-port nodes 2 each: 13 equations in
        // 12 port unknowns and the capacitor voltage.  Square, but with no
        // ground the potentials are fixed only up to a constant (and one
        // node's KCL is redundant), so the Jacobian is singular.
        assert_eq!(dae.n_equations(), 13);
        assert_eq!(dae.n_variables(), 13);
        assert!(matches!(
            crate::dae::pantelides_checked(&dae, &pool),
            Err(crate::dae::DaeStructureError::SingularJacobian(_))
        ));
    }

    /// The RC loop with a ground reference: a square DAE that the
    /// Σ-method accepts (index 1: the capacitor voltage is the only state).
    fn grounded_rc(pool: &ExprPool) -> (DAE, [Port; 7]) {
        let r_val = pool.symbol("R", crate::kernel::Domain::Real);
        let c_val = pool.symbol("C", crate::kernel::Domain::Real);
        let v_src = pool.symbol("Vs", crate::kernel::Domain::Real);
        let t = pool.symbol("t", crate::kernel::Domain::Real);
        let res = resistor("R1", r_val, pool);
        let cap = capacitor("C1", c_val, pool);
        let src = voltage_source("V1", v_src, pool);
        let gnd = ground("G", pool);
        let ports = [
            src.ports[0].clone(),
            src.ports[1].clone(),
            res.ports[0].clone(),
            res.ports[1].clone(),
            cap.ports[0].clone(),
            cap.ports[1].clone(),
            gnd.ports[0].clone(),
        ];
        let mut sys = System::new();
        sys.add_component(src);
        sys.add_component(res);
        sys.add_component(cap);
        sys.add_component(gnd);
        sys.connect(&ports[0], &ports[2]);
        sys.connect(&ports[3], &ports[4]);
        sys.connect(&ports[5], &ports[1]);
        sys.connect(&ports[1], &ports[6]);
        (sys.flatten(t, pool), ports)
    }

    #[test]
    fn grounded_rc_is_square_and_index_reducible() {
        let pool = p();
        let (dae, _) = grounded_rc(&pool);
        // Components 2 + 2 + 3 + 1; nodes {V.p, R.p} and {R.n, C.p} give 2
        // each, {C.n, V.n, G.p} gives 2 potential equalities and one KCL.
        assert_eq!(dae.n_equations(), 15);
        assert_eq!(dae.n_variables(), 15);
        let red = crate::dae::pantelides_checked(&dae, &pool).expect("index-reducible");
        assert!(
            red.reduced_dae.index.unwrap_or(0) <= 1,
            "{:?}",
            red.reduced_dae.index
        );
    }

    #[test]
    fn three_port_node_has_one_current_law() {
        let pool = p();
        let (dae, ports) = grounded_rc(&pool);
        let (cn, vn, g) = (&ports[5], &ports[1], &ports[6]);
        // Σ flows at the three-port node, not pairwise a.i + b.i = 0.
        let kcl = pool.add(vec![cn.flow, vn.flow, g.flow]);
        assert!(dae.equations.contains(&kcl));
        for (a, b) in [(cn, vn), (vn, g), (cn, g)] {
            assert!(!dae.equations.contains(&pool.add(vec![a.flow, b.flow])));
        }
    }

    #[test]
    fn connect_generates_two_equations() {
        let pool = p();
        let t = pool.symbol("t", crate::kernel::Domain::Real);
        let r_val = pool.symbol("R", crate::kernel::Domain::Real);
        let comp1 = resistor("R1", r_val, &pool);
        let comp2 = resistor("R2", r_val, &pool);
        let port_a = comp1.port("R1.n").unwrap().clone();
        let port_b = comp2.port("R2.p").unwrap().clone();
        let mut sys = System::new();
        sys.add_component(comp1);
        sys.add_component(comp2);
        sys.connect(&port_a, &port_b);
        let dae = sys.flatten(t, &pool);
        // 2 × 2 component equations + 2 for the node {R1.n, R2.p} (one
        // potential equality, one KCL) + flow = 0 at the open R1.p and R2.n.
        assert_eq!(dae.n_equations(), 8);
        assert_eq!(dae.n_variables(), 8);
        assert!(dae.equations.contains(&comp_open_flow(&pool, "R1.p")));
        assert!(dae.equations.contains(&comp_open_flow(&pool, "R2.n")));
    }

    fn comp_open_flow(pool: &ExprPool, port: &str) -> ExprId {
        Port::new(port, pool).flow
    }
}
