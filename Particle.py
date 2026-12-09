import numpy as n

class Particle:
    def __init__(self, label, r, mass, x, y, vx = 0, vy = 0):
        self.label = label
        self.radius = r
        self.mass = float(mass)
        self.state = n.array([[float(x), float(y)], [float(vx), float(vy)]])
        self.momentum = self.state[0, :] * self.state[1, :]

    def update(self, force: n.ndarray, dt):
        a = force / self.mass
        self.state[0, :] = self.state[0, :] + self.state[1, :] * dt + 0.5 * a * pow(dt, 2)
        self.state[1, :] = self.state[1, :] + a * dt

    def __repr__(self):
        return "Particle {0} at x = {1:.4f}m, y = {2:.4f}m, with velocity vx = {3:.4f}m/s, vy = {4:.4f}m/s".format(
            self.label,
            self.state[0, 0],
            self.state[0, 1],
            self.state[1, 0],
            self.state[1, 1]
        )