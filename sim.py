import numpy as n
from Particle import Particle
import pygame

pygame.init()
screen = pygame.display.set_mode((1280, 720))
clock = pygame.time.Clock()
running = True
dt = 0

p_p_m = 1280 / 100

G = 6.67430
M = 1000



def cast_position(pos, screen: pygame.Surface, pixels_per_meter):
    center = n.array([screen.get_width() / 2, screen.get_height() / 2])
    scr_pos = pos * pixels_per_meter
    scr_pos[1] = -scr_pos[1]
    scr_pos = scr_pos + center
    return [scr_pos[0], scr_pos[1]]

point = Particle("1", 1, 10, 20, 0, 0, n.sqrt(M * G / 20))
screen_pos = cast_position(point.state[0, :], screen, p_p_m)
game_pos = pygame.Vector2(screen_pos[0], screen_pos[1])
c = cast_position(n.array([0, 0]), screen, p_p_m)
center = pygame.Vector2(c[0], c[1])

while running:
    # Check if the x button is clicked
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    #screen.fill("black")

    pygame.draw.circle(screen, "red", game_pos, point.radius * p_p_m)
    pygame.draw.circle(screen, "blue", center, 1 * p_p_m)

    sq_dist = n.sum(n.square(point.state[0, :]))
    dist = n.sqrt(sq_dist)
    u = point.state[0, :] / dist
    magnitude = point.mass * M * G / sq_dist
    force = -u * magnitude
    point.update(force, dt)
    screen_pos = cast_position(point.state[0, :], screen, p_p_m)
    game_pos.x = screen_pos[0]
    game_pos.y = screen_pos[1]


    dt = clock.tick() / 1000

    pygame.display.flip()