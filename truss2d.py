"""
2D Truss Analysis using the Direct Stiffness Method
Supports: arbitrary geometry, pin/roller supports, nodal loads
Outputs: displacements, reactions, member axial forces, stresses
"""

import numpy as np

class Truss2D:
    def __init__(self):
        self.nodes = {}        # id -> (x, y)
        self.elements = []     # (node_i, node_j, E, A)
        self.supports = {}     # node_id -> (fix_x, fix_y) booleans
        self.loads = {}        # node_id -> (Fx, Fy)
        self.node_order = []   # ordered list of node ids

    def add_node(self, nid, x, y):
        self.nodes[nid] = (x, y)
        if nid not in self.node_order:
            self.node_order.append(nid)

    def add_element(self, ni, nj, E, A):
        self.elements.append((ni, nj, E, A))

    def add_support(self, nid, fix_x=True, fix_y=True):
        self.supports[nid] = (fix_x, fix_y)

    def add_load(self, nid, Fx=0.0, Fy=0.0):
        self.loads[nid] = (Fx, Fy)

    def solve(self):
        n = len(self.node_order)
        idx = {nid: i for i, nid in enumerate(self.node_order)}
        ndof = 2 * n

        K = np.zeros((ndof, ndof))
        F = np.zeros(ndof)

        # Assemble global stiffness matrix
        for (ni, nj, E, A) in self.elements:
            xi, yi = self.nodes[ni]
            xj, yj = self.nodes[nj]
            dx, dy = xj - xi, yj - yi
            L = np.hypot(dx, dy)
            c, s = dx / L, dy / L
            k = (E * A / L) * np.array([
                [ c*c,  c*s, -c*c, -c*s],
                [ c*s,  s*s, -c*s, -s*s],
                [-c*c, -c*s,  c*c,  c*s],
                [-c*s, -s*s,  c*s,  s*s],
            ])
            dofs = [2*idx[ni], 2*idx[ni]+1, 2*idx[nj], 2*idx[nj]+1]
            K[np.ix_(dofs, dofs)] += k

        # Assemble load vector
        for nid, (Fx, Fy) in self.loads.items():
            F[2*idx[nid]]     += Fx
            F[2*idx[nid]+1]   += Fy

        # Apply boundary conditions (penalty / partitioning)
        fixed_dofs = []
        for nid, (fx, fy) in self.supports.items():
            if fx: fixed_dofs.append(2*idx[nid])
            if fy: fixed_dofs.append(2*idx[nid]+1)
        free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

        # Solve reduced system
        u = np.zeros(ndof)
        if free_dofs:
            Kff = K[np.ix_(free_dofs, free_dofs)]
            Ff  = F[free_dofs]
            u[free_dofs] = np.linalg.solve(Kff, Ff)

        # Reactions
        R = K @ u - F

        # Member axial forces
        forces = {}
        for (ni, nj, E, A) in self.elements:
            xi, yi = self.nodes[ni]; xj, yj = self.nodes[nj]
            dx, dy = xj - xi, yj - yi
            L = np.hypot(dx, dy)
            c, s = dx / L, dy / L
            ui = u[2*idx[ni]:2*idx[ni]+2]
            uj = u[2*idx[nj]:2*idx[nj]+2]
            delta = (uj - ui)
            axial = (E * A / L) * (c*delta[0] + s*delta[1])
            stress = axial / A
            forces[(ni, nj)] = (axial, stress, L)

        return {
            "displacements": {nid: u[2*idx[nid]:2*idx[nid]+2] for nid in self.node_order},
            "reactions":     {nid: R[2*idx[nid]:2*idx[nid]+2] for nid in self.node_order},
            "member_forces": forces,
        }

    def report(self, result):
        print("=" * 60)
        print("NODAL DISPLACEMENTS")
        for nid, d in result["displacements"].items():
            print(f"  Node {nid}: ux = {d[0]:+.4e}, uy = {d[1]:+.4e}")
        print("-" * 60)
        print("SUPPORT REACTIONS")
        for nid, r in result["reactions"].items():
            if nid in self.supports:
                print(f"  Node {nid}: Rx = {r[0]:+.4e}, Ry = {r[1]:+.4e}")
        print("-" * 60)
        print("MEMBER AXIAL FORCES  (+ tension, - compression)")
        for (ni, nj), (N, sigma, L) in result["member_forces"].items():
            state = "TENSION" if N > 0 else "COMPRESSION" if N < 0 else "ZERO"
            print(f"  {ni}-{nj}:  N = {N:+.4e}  ({state}),  "
                  f"sigma = {sigma:+.4e},  L = {L:.4f}")
        print("=" * 60)


# ----------------------------------------------------------------------
# Example: 2-panel truss (Pratt-like) — classic textbook problem
# Nodes: 1(0,0), 2(2,0), 3(4,0), 4(2,2)
# Elements: 1-2, 2-3, 1-4, 4-2, 4-3
# Pin at node 1, roller at node 3 (vertical restraint)
# Load: 10 kN downward at node 4
# E = 200 GPa, A = 100 mm^2 = 1e-4 m^2
# ----------------------------------------------------------------------
if __name__ == "__main__":
    t = Truss2D()
    t.add_node(1, 0.0, 0.0)
    t.add_node(2, 2.0, 0.0)
    t.add_node(3, 4.0, 0.0)
    t.add_node(4, 2.0, 2.0)

    E = 200e9          # Pa
    A = 1e-4           # m^2

    t.add_element(1, 2, E, A)
    t.add_element(2, 3, E, A)
    t.add_element(1, 4, E, A)
    t.add_element(4, 2, E, A)
    t.add_element(4, 3, E, A)

    t.add_support(1, True, True)    # pinned
    t.add_support(3, False, True)   # roller (y fixed only)

    t.add_load(4, 0.0, -10e3)       # 10 kN downward

    result = t.solve()
    t.report(result)
