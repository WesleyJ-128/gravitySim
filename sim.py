import numpy as n
from Particle import Particle
import pygame

pygame.init()
screen = pygame.display.set_mode((1280, 720))
clock = pygame.time.Clock()
running = True
dt = 0

p_p_m = 1280 / 1000

G = 6.67430
M = 1000



def cast_position(pos, screen: pygame.Surface, pixels_per_meter):
    center = n.array([screen.get_width() / 2, screen.get_height() / 2])
    scr_pos = pos * pixels_per_meter
    scr_pos[1] = -scr_pos[1]
    scr_pos = scr_pos + center
    return [scr_pos[0], scr_pos[1]]

point1 = Particle("1", 1, 10, 20, 0)#, 0, n.sqrt(10 * G / 20))
screen_pos = cast_position(point1.state[0, :], screen, p_p_m)
game_pos_1 = pygame.Vector2(screen_pos[0], screen_pos[1])

point2 = Particle("2", 1, 10, 0, 0, 0, 1)
screen_pos = cast_position(point2.state[0, :], screen, p_p_m)
game_pos_2 = pygame.Vector2(screen_pos[0], screen_pos[1])

while running:
    # Check if the x button is clicked
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    #screen.fill("black")

    pygame.draw.circle(screen, "red", game_pos_1, point1.radius * p_p_m)
    pygame.draw.circle(screen, "blue", game_pos_2, point2.radius * p_p_m)

    delta = point1.state[0, :] - point2.state[0, :]
    sq_dist = n.sum(n.square(delta))
    dist = n.sqrt(sq_dist)
    u = delta / dist
    magnitude = point1.mass * point2.mass * G / sq_dist
    force = u * magnitude
    
    point1.update(-force, dt)
    point2.update(force, dt)

    screen_pos = cast_position(point1.state[0, :], screen, p_p_m)
    game_pos_1.x = screen_pos[0]
    game_pos_1.y = screen_pos[1]

    screen_pos = cast_position(point2.state[0, :], screen, p_p_m)
    game_pos_2.x = screen_pos[0]
    game_pos_2.y = screen_pos[1]


    dt = clock.tick() / 1000

    pygame.display.flip()