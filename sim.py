import numpy as n
from Particle import Particle
from RK4 import RK4_predictors, RK375_predictors
import pygame

pygame.init()
screen = pygame.display.set_mode((1280, 720))
clock = pygame.time.Clock()
running = True
dt = 0

p_p_m = 720 / 300

G = 6.67430
M = 1000



def cast_position(pos, screen: pygame.Surface, pixels_per_meter):
    center = n.array([screen.get_width() / 2, screen.get_height() / 2])
    scr_pos = pos * pixels_per_meter
    scr_pos[1] = -scr_pos[1]
    scr_pos = scr_pos + center
    return [scr_pos[0], scr_pos[1]]

def grav_accel(pos1, pos2, mass2):
    delta = pos2 - pos1
    sq_dist = n.sum(n.square(delta), axis=1, keepdims=True)
    dist = n.sqrt(sq_dist)
    u = delta / dist
    return n.sum(u * mass2 * G / sq_dist, axis=0, keepdims=True)
    



point2 = Particle("2", 1, 100, 100, 0, 0, n.sqrt(G * 10000 / 100))
screen_pos = cast_position(point2.pos, screen, p_p_m)
game_pos_2 = pygame.Vector2(screen_pos[0], screen_pos[1])

vec = n.array([n.sqrt(G * point2.mass / 10), n.sqrt(G * 10000 / 100)])
u = vec / n.sqrt(n.sum(n.square(vec)))
v3 = u * n.sqrt(G * 10000 / 100)
point3 = Particle("3", 1, 10, 100, 10, v3[0], v3[1])
screen_pos = cast_position(point3.pos, screen, p_p_m)
game_pos_3 = pygame.Vector2(screen_pos[0], screen_pos[1])

v1 = -(point2.momentum + point3.momentum) / 10000
point1 = Particle("1", 1, 10000, 0, 0, v1[0], v1[1])
screen_pos = cast_position(point1.pos, screen, p_p_m)
game_pos_1 = pygame.Vector2(screen_pos[0], screen_pos[1])

while running:
    # Check if the x button is clicked
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    #screen.fill("black")

    pygame.draw.circle(screen, "red", game_pos_1, point1.radius * p_p_m)
    pygame.draw.circle(screen, "blue", game_pos_2, point2.radius * p_p_m)
    pygame.draw.circle(screen, "green", game_pos_3, point3.radius * p_p_m)

    slopes = RK375_predictors(
        0,
        dt,
        n.vstack([point1.vel, point2.vel, point3.vel, point1.pos, point2.pos, point3.pos]),
        [
            lambda t, ys: grav_accel(ys[3, :], n.vstack([ys[4, :], ys[5, :]]), n.vstack([point2.mass, point3.mass])),
            lambda t, ys: grav_accel(ys[4, :], n.vstack([ys[3, :], ys[5, :]]), n.vstack([point1.mass, point3.mass])),
            lambda t, ys: grav_accel(ys[5, :], n.vstack([ys[3, :], ys[4, :]]), n.vstack([point1.mass, point2.mass])),
            lambda t, ys: ys[0, :],
            lambda t, ys: ys[1, :],
            lambda t, ys: ys[2, :],
        ]
    )
    
    point1.pos = point1.pos + dt * slopes[3, :]
    point2.pos = point2.pos + dt * slopes[4, :]
    point3.pos = point3.pos + dt * slopes[5, :]
    point1.vel = point1.vel + dt * slopes[0, :]
    point2.vel = point2.vel + dt * slopes[1, :]
    point3.vel = point3.vel + dt * slopes[2, :]

    screen_pos = cast_position(point1.pos, screen, p_p_m)
    game_pos_1.x = screen_pos[0]
    game_pos_1.y = screen_pos[1]

    screen_pos = cast_position(point2.pos, screen, p_p_m)
    game_pos_2.x = screen_pos[0]
    game_pos_2.y = screen_pos[1]

    screen_pos = cast_position(point3.pos, screen, p_p_m)
    game_pos_3.x = screen_pos[0]
    game_pos_3.y = screen_pos[1]


    dt = clock.tick() / 1000

    pygame.display.flip()