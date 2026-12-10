import numpy as n

class Particle:
    def __init__(self, label, r, mass, x, y, vx = 0, vy = 0):
        self.label = label
        self.radius = r
        self.mass = float(mass)
        self.state = n.array([[float(x), float(y)], [float(vx), float(vy)]])
        self.momentum = self.state[0, :] * self.state[1, :]

    @property
    def pos(self):
        return self.state[0, :]

    @pos.setter
    def pos(self, obj):
        if not isinstance(obj, n.ndarray):
            raise TypeError(
                f"obj must be a 1x2 Numpy array, not {obj.__class__.__name__}"
            )
        self.state[0, :] = obj

    @property
    def vel(self):
        return self.state[1, :]

    @vel.setter
    def vel(self, obj):
        if not isinstance(obj, n.ndarray):
            raise TypeError(
                f"obj must be a 1x2 Numpy array, not {obj.__class__.__name__}"
            )
        self.state[1, :] = obj


    def update(self, force: n.ndarray, dt):
        a = force / self.mass
        self.pos = self.pos + self.vel * dt + 0.5 * a * pow(dt, 2)
        self.vel = self.vel + a * dt

    def __repr__(self):
        return "Particle {0} at x = {1:.4f}m, y = {2:.4f}m, with velocity vx = {3:.4f}m/s, vy = {4:.4f}m/s".format(
            self.label,
            self.pos[0],
            self.pos[1],
            self.vel[0],
            self.vel[1]
        )