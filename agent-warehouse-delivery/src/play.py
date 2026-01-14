"""
Play mode script for watching trained agents
"""
import pygame
from src.env import TwoAgentWarehouseGame
from src.agents import DQNAgent
from src.config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, FPS,
    MODEL_PATH_A0_BEST, MODEL_PATH_A0_LATEST, MODEL_PATH_A1_BEST, MODEL_PATH_A1_LATEST,
    YELLOW
)


def play_mode():
    """Play mode to watch trained agents"""
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("2-Agent Warehouse Delivery - Play Mode")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 20)
    
    env = TwoAgentWarehouseGame()
    agent0 = DQNAgent(18, 6, 0)
    agent1 = DQNAgent(18, 6, 1)
    
    # Try loading best models first, then latest
    if not (agent0.load_model(MODEL_PATH_A0_BEST) or agent0.load_model(MODEL_PATH_A0_LATEST)) or \
       not (agent1.load_model(MODEL_PATH_A1_BEST) or agent1.load_model(MODEL_PATH_A1_LATEST)):
        print("No trained models found! Train first.")
        pygame.quit()
        return
    
    print("=== PLAY MODE ===")
    print("Press Q to quit, R to restart")
    
    states = env.reset()
    running = True
    done = False
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_r:
                    states = env.reset()
                    done = False
        
        if not done:
            actions = [
                agent0.select_action(states[0], training=False),
                agent1.select_action(states[1], training=False)
            ]
            next_states, rewards, done = env.step(actions)
            states = next_states
        
        env.render(screen, font, small_font)
        
        if done:
            game_over = font.render('COMPLETED - Press R to Restart', True, YELLOW)
            screen.blit(game_over, (WINDOW_WIDTH // 2 - 140, WINDOW_HEIGHT // 2))
        
        pygame.display.flip()
        clock.tick(FPS)
    
    pygame.quit()
