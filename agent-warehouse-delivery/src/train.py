"""
Training script for Two-Agent Warehouse Delivery RL
Supports fast training and visual training modes
"""
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import pygame
from src.env import TwoAgentWarehouseGame
from src.agents import DQNAgent
from src.config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, FPS, VISUAL_TRAINING_FPS,
    TARGET_UPDATE, SAVE_INTERVAL, EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA,
    MODEL_PATH_A0_BEST, MODEL_PATH_A0_LATEST, MODEL_PATH_A1_BEST, MODEL_PATH_A1_LATEST,
    REWARD_PLOT_PATH, TRAINING_LOG_PATH, YELLOW
)


def plot_rewards(episode_deliveries, episode_rewards, save_path=REWARD_PLOT_PATH):
    """Plot and save reward visualization"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    episodes = np.arange(len(episode_deliveries))
    
    # Plot deliveries per episode
    ax1.plot(episodes, episode_deliveries, 'b-', alpha=0.3, label='Deliveries per Episode')
    if len(episode_deliveries) >= 50:
        window = min(50, len(episode_deliveries))
        moving_avg = np.convolve(episode_deliveries, np.ones(window)/window, mode='valid')
        ax1.plot(episodes[window-1:], moving_avg, 'b-', linewidth=2, label=f'Moving Avg ({window} episodes)')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Deliveries')
    ax1.set_title('Deliveries per Episode')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot rewards per episode
    if episode_rewards:
        ax2.plot(episodes, episode_rewards, 'g-', alpha=0.3, label='Total Reward per Episode')
        if len(episode_rewards) >= 50:
            window = min(50, len(episode_rewards))
            moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
            ax2.plot(episodes[window-1:], moving_avg, 'g-', linewidth=2, label=f'Moving Avg ({window} episodes)')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Total Reward')
        ax2.set_title('Total Reward per Episode')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[PLOT] Saved reward visualization to {save_path}")


def save_training_log(episode, deliveries, reward, epsilon, log_path=TRAINING_LOG_PATH):
    """Save training statistics to CSV"""
    file_exists = os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['episode', 'deliveries', 'total_reward', 'epsilon'])
        writer.writerow([episode, deliveries, reward, epsilon])


def fast_train_mode(num_episodes=3000):
    """Fast training mode without visualization"""
    env = TwoAgentWarehouseGame()
    state_size = 18
    action_size = 6
    
    agent0 = DQNAgent(state_size, action_size, 0)
    agent1 = DQNAgent(state_size, action_size, 1)
    
    # Try loading latest models first, then best
    loaded0 = agent0.load_model(MODEL_PATH_A0_LATEST) or agent0.load_model(MODEL_PATH_A0_BEST)
    loaded1 = agent1.load_model(MODEL_PATH_A1_LATEST) or agent1.load_model(MODEL_PATH_A1_BEST)
    
    # Get starting episode from loaded models
    start_episode = max(agent0.episode, agent1.episode)
    if loaded0 or loaded1:
        print(f"[RESUME] Continuing from episode {start_episode}")
    
    print("=" * 70)
    print("=== 2-AGENT WAREHOUSE (SEPARATE NETWORKS) - FAST TRAINING ===")
    print(f"Training for {num_episodes} episodes (starting from episode {start_episode})")
    print(f"Early stopping patience: {EARLY_STOP_PATIENCE} episodes")
    print("=" * 70)
    
    episode_deliveries = []
    episode_rewards = []
    best_deliveries = 0
    best_avg_deliveries = 0
    patience_counter = 0
    best_episode = start_episode
    
    try:
        for episode in range(start_episode, start_episode + num_episodes):
            states = env.reset()
            done = False
            total_reward = [0, 0]
            
            while not done:
                actions = [
                    agent0.select_action(states[0], training=True),
                    agent1.select_action(states[1], training=True)
                ]
                
                next_states, rewards, done = env.step(actions)
                
                total_reward[0] += rewards[0]
                total_reward[1] += rewards[1]
                
                agent0.memory.push(states[0], actions[0], rewards[0], next_states[0], done)
                agent1.memory.push(states[1], actions[1], rewards[1], next_states[1], done)
                
                agent0.train_step()
                agent1.train_step()
                
                states = next_states
            
            episode_deliveries.append(env.total_delivered)
            episode_rewards.append(sum(total_reward))
            
            # Update best performance
            if env.total_delivered > best_deliveries:
                best_deliveries = env.total_delivered
            
            # Update episode counters
            agent0.episode = episode
            agent1.episode = episode
            
            # Calculate moving average for early stopping
            if len(episode_deliveries) >= 50:
                current_avg = np.mean(episode_deliveries[-50:])
                if current_avg > best_avg_deliveries + EARLY_STOP_MIN_DELTA:
                    best_avg_deliveries = current_avg
                    best_episode = episode
                    patience_counter = 0
                    
                    # Save best models
                    agent0.save_model(MODEL_PATH_A0_BEST)
                    agent1.save_model(MODEL_PATH_A1_BEST)
                    print(f"\n[✓ BEST] Episode {episode} | Avg Deliveries: {current_avg:.2f} | Saved best models")
                else:
                    patience_counter += 1
            else:
                # Save best if it's the best so far (early episodes)
                if env.total_delivered > best_deliveries:
                    best_avg_deliveries = np.mean(episode_deliveries)
                    best_episode = episode
                    agent0.save_model(MODEL_PATH_A0_BEST)
                    agent1.save_model(MODEL_PATH_A1_BEST)
            
            # Early stopping check
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n[EARLY STOP] No improvement for {EARLY_STOP_PATIENCE} episodes")
                print(f"Best performance at episode {best_episode} with avg deliveries: {best_avg_deliveries:.2f}")
                break
            
            if episode % TARGET_UPDATE == 0:
                agent0.update_target_network()
                agent1.update_target_network()
            
            agent0.decay_epsilon()
            agent1.decay_epsilon()
            
            # Save latest models periodically
            if episode % SAVE_INTERVAL == 0:
                agent0.save_model(MODEL_PATH_A0_LATEST)
                agent1.save_model(MODEL_PATH_A1_LATEST)
                print(f"\n[CHECKPOINT] Episode {episode} | Saved latest models")
                
                # Update reward plot periodically
                if episode % (SAVE_INTERVAL * 2) == 0:
                    plot_rewards(episode_deliveries, episode_rewards)
            
            # Save training log
            save_training_log(episode, env.total_delivered, sum(total_reward), agent0.epsilon)
            
            if episode % 50 == 0:
                avg_del = np.mean(episode_deliveries[-50:]) if len(episode_deliveries) >= 50 else np.mean(episode_deliveries)
                max_del = np.max(episode_deliveries[-50:]) if len(episode_deliveries) >= 50 else np.max(episode_deliveries)
                print(f"\nEpisode {episode:5d} | Avg: {avg_del:5.2f} | Max: {max_del:3.0f} | Best: {best_deliveries:3.0f} | "
                      f"Best Avg: {best_avg_deliveries:5.2f} | Patience: {patience_counter}/{EARLY_STOP_PATIENCE} | ε: {agent0.epsilon:.4f}")
            elif episode % 10 == 0:
                print(f"Episode {episode:5d} | Deliveries: {np.mean(episode_deliveries[-10:]):5.2f} | "
                      f"Patience: {patience_counter}/{EARLY_STOP_PATIENCE}", end='\r')
        
        print("\n" + "=" * 70)
        print("=== TRAINING COMPLETED ===")
        print(f"Best Deliveries: {best_deliveries}")
        print(f"Best Average Deliveries: {best_avg_deliveries:.2f} (at episode {best_episode})")
        print("=" * 70)
        
        # Final reward plot
        plot_rewards(episode_deliveries, episode_rewards)
        
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")
    finally:
        # Save latest models
        agent0.save_model(MODEL_PATH_A0_LATEST)
        agent1.save_model(MODEL_PATH_A1_LATEST)
        print("Training complete! Latest models saved.")


def visual_train_mode(num_episodes=3000):
    """Visual training mode with live rendering"""
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("2-Agent Warehouse Delivery - Training")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 20)
    
    env = TwoAgentWarehouseGame()
    state_size = 18
    action_size = 6
    
    agent0 = DQNAgent(state_size, action_size, 0)
    agent1 = DQNAgent(state_size, action_size, 1)
    
    # Try loading latest models first, then best
    loaded0 = agent0.load_model(MODEL_PATH_A0_LATEST) or agent0.load_model(MODEL_PATH_A0_BEST)
    loaded1 = agent1.load_model(MODEL_PATH_A1_LATEST) or agent1.load_model(MODEL_PATH_A1_BEST)
    
    # Get starting episode from loaded models
    start_episode = max(agent0.episode, agent1.episode)
    if loaded0 or loaded1:
        print(f"[RESUME] Continuing from episode {start_episode}")
    
    print("=" * 70)
    print("=== 2-AGENT WAREHOUSE (SEPARATE NETWORKS) - VISUAL TRAINING ===")
    print(f"Training for {num_episodes} episodes (starting from episode {start_episode})")
    print(f"Early stopping patience: {EARLY_STOP_PATIENCE} episodes")
    print("Press Q to quit, S to switch to fast mode, P to pause")
    print("=" * 70)
    
    episode_deliveries = []
    episode_rewards = []
    best_deliveries = 0
    best_avg_deliveries = 0
    patience_counter = 0
    best_episode = start_episode
    paused = False
    
    try:
        for episode in range(start_episode, start_episode + num_episodes):
            states = env.reset()
            done = False
            total_reward = [0, 0]
            
            while not done:
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        raise KeyboardInterrupt
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q:
                            raise KeyboardInterrupt
                        elif event.key == pygame.K_s:
                            print("\n[SWITCHING] Switching to fast training mode...")
                            pygame.quit()
                            # Continue training in fast mode
                            remaining_episodes = num_episodes - episode
                            if remaining_episodes > 0:
                                fast_train_mode(remaining_episodes)
                            return
                        elif event.key == pygame.K_p:
                            paused = not paused
                            print("\n[PAUSED]" if paused else "\n[RESUMED]")
                
                if paused:
                    # Show paused message
                    env.render(screen, font, small_font)
                    pause_text = font.render('PAUSED - Press P to Resume', True, YELLOW)
                    screen.blit(pause_text, (WINDOW_WIDTH // 2 - 120, WINDOW_HEIGHT // 2))
                    pygame.display.flip()
                    clock.tick(10)
                    continue
                
                # Select actions
                actions = [
                    agent0.select_action(states[0], training=True),
                    agent1.select_action(states[1], training=True)
                ]
                
                next_states, rewards, done = env.step(actions)
                
                total_reward[0] += rewards[0]
                total_reward[1] += rewards[1]
                
                agent0.memory.push(states[0], actions[0], rewards[0], next_states[0], done)
                agent1.memory.push(states[1], actions[1], rewards[1], next_states[1], done)
                
                agent0.train_step()
                agent1.train_step()
                
                states = next_states
                
                # Render
                env.render(screen, font, small_font)
                
                # Add episode info overlay
                episode_text = small_font.render(
                    f'Episode: {episode} | Avg: {np.mean(episode_deliveries[-50:]):.2f}' if episode_deliveries else f'Episode: {episode}',
                    True, YELLOW)
                screen.blit(episode_text, (10, 10))
                
                pygame.display.flip()
                clock.tick(VISUAL_TRAINING_FPS)
            
            episode_deliveries.append(env.total_delivered)
            episode_rewards.append(sum(total_reward))
            
            # Update episode counters
            agent0.episode = episode
            agent1.episode = episode
            
            # Update best performance
            if env.total_delivered > best_deliveries:
                best_deliveries = env.total_delivered
            
            # Calculate moving average for early stopping
            if len(episode_deliveries) >= 50:
                current_avg = np.mean(episode_deliveries[-50:])
                if current_avg > best_avg_deliveries + EARLY_STOP_MIN_DELTA:
                    best_avg_deliveries = current_avg
                    best_episode = episode
                    patience_counter = 0
                    
                    # Save best models
                    agent0.save_model(MODEL_PATH_A0_BEST)
                    agent1.save_model(MODEL_PATH_A1_BEST)
                    print(f"\n[✓ BEST] Episode {episode} | Avg Deliveries: {current_avg:.2f} | Saved best models")
                else:
                    patience_counter += 1
            else:
                if env.total_delivered > best_deliveries:
                    best_avg_deliveries = np.mean(episode_deliveries)
                    best_episode = episode
                    agent0.save_model(MODEL_PATH_A0_BEST)
                    agent1.save_model(MODEL_PATH_A1_BEST)
            
            # Early stopping check
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n[EARLY STOP] No improvement for {EARLY_STOP_PATIENCE} episodes")
                print(f"Best performance at episode {best_episode} with avg deliveries: {best_avg_deliveries:.2f}")
                break
            
            if episode % TARGET_UPDATE == 0:
                agent0.update_target_network()
                agent1.update_target_network()
            
            agent0.decay_epsilon()
            agent1.decay_epsilon()
            
            # Save latest models periodically
            if episode % SAVE_INTERVAL == 0:
                agent0.save_model(MODEL_PATH_A0_LATEST)
                agent1.save_model(MODEL_PATH_A1_LATEST)
                print(f"\n[CHECKPOINT] Episode {episode} | Saved latest models")
                
                # Update reward plot periodically
                if episode % (SAVE_INTERVAL * 2) == 0:
                    plot_rewards(episode_deliveries, episode_rewards)
            
            # Save training log
            save_training_log(episode, env.total_delivered, sum(total_reward), agent0.epsilon)
            
            if episode % 50 == 0:
                avg_del = np.mean(episode_deliveries[-50:]) if len(episode_deliveries) >= 50 else np.mean(episode_deliveries)
                max_del = np.max(episode_deliveries[-50:]) if len(episode_deliveries) >= 50 else np.max(episode_deliveries)
                print(f"\nEpisode {episode:5d} | Avg: {avg_del:5.2f} | Max: {max_del:3.0f} | Best: {best_deliveries:3.0f} | "
                      f"Best Avg: {best_avg_deliveries:5.2f} | Patience: {patience_counter}/{EARLY_STOP_PATIENCE} | ε: {agent0.epsilon:.4f}")
            elif episode % 10 == 0:
                print(f"Episode {episode:5d} | Deliveries: {np.mean(episode_deliveries[-10:]):5.2f} | "
                      f"Patience: {patience_counter}/{EARLY_STOP_PATIENCE}", end='\r')
        
        print("\n" + "=" * 70)
        print("=== TRAINING COMPLETED ===")
        print(f"Best Deliveries: {best_deliveries}")
        print(f"Best Average Deliveries: {best_avg_deliveries:.2f} (at episode {best_episode})")
        print("=" * 70)
        
        # Final reward plot
        plot_rewards(episode_deliveries, episode_rewards)
        
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")
    finally:
        # Save latest models
        agent0.save_model(MODEL_PATH_A0_LATEST)
        agent1.save_model(MODEL_PATH_A1_LATEST)
        pygame.quit()
        print("Training complete! Latest models saved.")
