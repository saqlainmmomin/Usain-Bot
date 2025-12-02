import pygame
import math
import numpy as np
import Box2D
from Box2D.b2 import (polygonShape, circleShape)

class Visuals:
    def __init__(self, width=1200, height=600):
        pygame.init()
        self.W, self.H = width, height
        # Enable Double Buffering to kill flickering
        self.screen = pygame.display.set_mode((self.W, self.H), pygame.DOUBLEBUF)
        pygame.display.set_caption("Project Bolt: Minimalist View")
        self.clock = pygame.time.Clock()
        
        self.font = pygame.font.SysFont("Consolas", 16)
        self.zoom = 40.0  # Zoom level (Pixels per meter)
        
        # Camera smoothing state
        self.camera_x = 0.0
        
        # Colors (Minimalist Theme)
        self.c_bg = (0, 0, 0)        # Pure Black
        self.c_ground = (50, 200, 50)
        self.c_hull = (200, 200, 200)
        self.c_leg1 = (200, 50, 50)  # Red Leg (Right)
        self.c_leg2 = (50, 50, 200)  # Blue Leg (Left)

    def to_screen(self, vec, camera_x):
        """Convert physics coordinates to screen pixels"""
        # x: relative to camera, centered
        sx = (vec[0] - camera_x) * self.zoom + self.W/3
        # y: inverted (physics y=0 is bottom)
        sy = self.H - 100 - (vec[1] * self.zoom)
        return int(sx), int(sy)

    def draw_polygon(self, body, color, camera_x):
        """Draws the actual shape of a physics body"""
        for fixture in body.fixtures:
            shape = fixture.shape
            if isinstance(shape, polygonShape):
                # Transform local vertices to world coordinates
                vertices = [(body.transform * v) for v in shape.vertices]
                # Transform world to screen
                screen_points = [self.to_screen(v, camera_x) for v in vertices]
                pygame.draw.polygon(self.screen, color, screen_points)
                # No outline needed against black background for high contrast

    def render(self, env, info, episode, reward):
        # 1. FPS Limit
        self.clock.tick(60) 
        
        # 2. Camera Tracking (Smoothed)
        target_x = env.hull.position.x
        self.camera_x += (target_x - self.camera_x) * 0.05
        
        # 3. Draw Scene
        self.screen.fill(self.c_bg)
        
        # Draw Ground Line (Static reference)
        ground_y = self.H - 100
        pygame.draw.line(self.screen, self.c_ground, (0, ground_y), (self.W, ground_y), 2)
        
        # 4. Draw Runner Bodies
        # HULL
        self.draw_polygon(env.hull, self.c_hull, self.camera_x)
        
        # LEGS (Fixed Coloring: Leg 1 = 0,1; Leg 2 = 2,3)
        for i, leg in enumerate(env.legs):
            color = self.c_leg1 if i < 2 else self.c_leg2
            self.draw_polygon(leg, color, self.camera_x)

        # 5. Draw HUD
        hud_lines = [
            f"EPISODE: {episode}",
            f"SPEED:   {info.get('speed', 0)*3.6:.1f} km/h",
            f"REWARD:  {reward:.1f}"
        ]
        
        for i, line in enumerate(hud_lines):
            t = self.font.render(line, True, (255, 255, 255))
            self.screen.blit(t, (20, 20 + i*20))

        # 6. Event Handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
                
        pygame.display.flip()
        return True