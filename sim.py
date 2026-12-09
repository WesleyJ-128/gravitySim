import numpy as n
from Particle import Particle

test = Particle("1", 1, 1, 0.0, 0.0, 0.0, 0.0)
time = 0

force = n.array([1, 0])

print(f"Time: {time}s")
print(test)
for i in range(1, 11):
    time += 1
    print(f"Time: {time}s")
    test.update(force, 1)
    print(test)