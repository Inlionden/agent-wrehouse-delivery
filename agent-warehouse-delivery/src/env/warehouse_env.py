"""
Two-Agent Warehouse Delivery Environment
"""
import pygame
import numpy as np
import random
from src.env.order import Order, DeliveryAgent
from src.config import (
    GRID_SIZE, MAX_CARRY_PER_AGENT, MAX_ACTIVE_ORDERS, ORDER_SPAWN_RATE,
    CELL_SIZE, WINDOW_HEIGHT, BLACK, GRAY, DARK_GREEN, GREEN, WHITE,
    RED, YELLOW, CYAN, BLUE, PURPLE
)


class TwoAgentWarehouseGame:
    """Environment for two-agent warehouse delivery game"""
    
    def __init__(self):
        self.grid_size = GRID_SIZE
        self.reset()
    
    def reset(self):
        """Reset the environment to initial state"""
        self.warehouse_x = GRID_SIZE // 2
        self.warehouse_y = GRID_SIZE // 2
        
        self.agents = [
            DeliveryAgent(0, self.warehouse_x, self.warehouse_y, BLUE),
            DeliveryAgent(1, self.warehouse_x, self.warehouse_y, PURPLE)
        ]
        
        self.available_orders = []
        self.total_orders_spawned = 0
        self.total_delivered = 0
        
        for _ in range(2):
            self._spawn_order()
        
        self.steps = 0
        self.max_steps = 300
        
        return self._get_states()
    
    def _spawn_order(self):
        """Spawn a new order at a random location"""
        if len(self.available_orders) >= MAX_ACTIVE_ORDERS:
            return False
        
        attempts = 0
        while attempts < 30:
            x = random.randint(0, self.grid_size - 1)
            y = random.randint(0, self.grid_size - 1)
            
            if (x, y) != (self.warehouse_x, self.warehouse_y):
                occupied = any(o.delivery_x == x and o.delivery_y == y 
                              for o in self.available_orders)
                for agent in self.agents:
                    occupied = occupied or any(o.delivery_x == x and o.delivery_y == y 
                                              for o in agent.carrying_orders)
                
                if not occupied:
                    order = Order(self.total_orders_spawned, x, y)
                    self.available_orders.append(order)
                    self.total_orders_spawned += 1
                    return True
            
            attempts += 1
        return False
    
    def _get_state_for_agent(self, agent_id):
        """Get state representation for a specific agent"""
        agent = self.agents[agent_id]
        other_agent = self.agents[1 - agent_id]
        
        state_parts = []
        
        # Agent's own position
        state_parts.extend([
            agent.x / self.grid_size,
            agent.y / self.grid_size,
            1 if (agent.x, agent.y) == (self.warehouse_x, self.warehouse_y) else 0,
            len(agent.carrying_orders) / MAX_CARRY_PER_AGENT,
            1 if agent.can_carry_more() else 0
        ])
        
        # Distance to warehouse
        warehouse_dist = (abs(agent.x - self.warehouse_x) + 
                         abs(agent.y - self.warehouse_y)) / (2 * self.grid_size)
        state_parts.append(warehouse_dist)
        
        # Nearest available order
        if self.available_orders:
            nearest = min(self.available_orders,
                         key=lambda o: abs(o.delivery_x - agent.x) + abs(o.delivery_y - agent.y))
            state_parts.extend([
                nearest.delivery_x / self.grid_size,
                nearest.delivery_y / self.grid_size,
                (abs(nearest.delivery_x - agent.x) + abs(nearest.delivery_y - agent.y)) / (2 * self.grid_size),
                1
            ])
        else:
            state_parts.extend([0, 0, 0, 0])
        
        # Nearest carrying order
        if agent.carrying_orders:
            nearest_carry = min(agent.carrying_orders,
                               key=lambda o: abs(o.delivery_x - agent.x) + abs(o.delivery_y - agent.y))
            state_parts.extend([
                nearest_carry.delivery_x / self.grid_size,
                nearest_carry.delivery_y / self.grid_size,
                (abs(nearest_carry.delivery_x - agent.x) + abs(nearest_carry.delivery_y - agent.y)) / (2 * self.grid_size),
                1
            ])
        else:
            state_parts.extend([0, 0, 0, 0])
        
        # Other agent info
        state_parts.extend([
            other_agent.x / self.grid_size,
            other_agent.y / self.grid_size,
            len(other_agent.carrying_orders) / MAX_CARRY_PER_AGENT
        ])
        
        # Global info
        state_parts.append(len(self.available_orders) / MAX_ACTIVE_ORDERS)
        
        return np.array(state_parts, dtype=np.float32)
    
    def _get_states(self):
        """Get states for both agents"""
        return [self._get_state_for_agent(0), self._get_state_for_agent(1)]
    
    def step(self, actions):
        """Execute actions for both agents and return next states, rewards, and done flag"""
        self.steps += 1
        rewards = [0, 0]
        
        for i, (agent, action) in enumerate(zip(self.agents, actions)):
            if action == 0:  # Up
                agent.y = max(0, agent.y - 1)
            elif action == 1:  # Down
                agent.y = min(self.grid_size - 1, agent.y + 1)
            elif action == 2:  # Left
                agent.x = max(0, agent.x - 1)
            elif action == 3:  # Right
                agent.x = min(self.grid_size - 1, agent.x + 1)
            elif action == 4:  # Pickup
                if (agent.x, agent.y) == (self.warehouse_x, self.warehouse_y):
                    if self.available_orders and agent.can_carry_more():
                        order = self.available_orders.pop(0)
                        agent.pickup_order(order)
                        rewards[i] += 3
                    else:
                        rewards[i] -= 1
                else:
                    rewards[i] -= 2
            elif action == 5:  # Deliver
                delivered = False
                for order in agent.carrying_orders[:]:
                    if (agent.x, agent.y) == (order.delivery_x, order.delivery_y):
                        agent.deliver_order(order)
                        self.total_delivered += 1
                        rewards[i] += 20
                        delivered = True
                        break
                
                if not delivered:
                    rewards[i] -= 2
            
            rewards[i] -= 0.02
        
        if random.random() < ORDER_SPAWN_RATE:
            self._spawn_order()
        
        done = self.steps >= self.max_steps
        
        return self._get_states(), rewards, done
    
    def render(self, screen, font, small_font):
        """Render the current state of the environment"""
        screen.fill(BLACK)
        
        # Grid
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE - 2, CELL_SIZE - 2)
                pygame.draw.rect(screen, GRAY, rect, 1)
        
        # Warehouse
        wh_rect = pygame.Rect(self.warehouse_x * CELL_SIZE + 5, self.warehouse_y * CELL_SIZE + 5,
                             CELL_SIZE - 10, CELL_SIZE - 10)
        pygame.draw.rect(screen, DARK_GREEN, wh_rect)
        pygame.draw.rect(screen, GREEN, wh_rect, 4)
        w_text = font.render('W', True, WHITE)
        screen.blit(w_text, w_text.get_rect(center=wh_rect.center))
        
        if self.available_orders:
            count_text = small_font.render(str(len(self.available_orders)), True, WHITE)
            count_rect = count_text.get_rect(center=(self.warehouse_x * CELL_SIZE + CELL_SIZE - 15,
                                                     self.warehouse_y * CELL_SIZE + 15))
            pygame.draw.circle(screen, RED, count_rect.center, 12)
            screen.blit(count_text, count_rect)
        
        # Orders
        all_orders = self.available_orders + [o for agent in self.agents for o in agent.carrying_orders]
        for order in all_orders:
            color = (150, 150, 150) if order.picked_by is None else order.color
            border_color = GRAY if order.picked_by is None else YELLOW
            border_width = 2 if order.picked_by is None else 4
            
            delivery_rect = pygame.Rect(order.delivery_x * CELL_SIZE + 8, order.delivery_y * CELL_SIZE + 8,
                                       CELL_SIZE - 16, CELL_SIZE - 16)
            pygame.draw.rect(screen, color, delivery_rect)
            pygame.draw.rect(screen, border_color, delivery_rect, border_width)
            id_text = small_font.render(f"#{order.id}", True, WHITE)
            screen.blit(id_text, id_text.get_rect(center=delivery_rect.center))
        
        # Agents
        for agent in self.agents:
            agent_rect = pygame.Rect(agent.x * CELL_SIZE + 3, agent.y * CELL_SIZE + 3,
                                    CELL_SIZE - 6, CELL_SIZE - 6)
            pygame.draw.rect(screen, agent.color, agent_rect, 0, border_radius=10)
            pygame.draw.rect(screen, WHITE, agent_rect, 3, border_radius=10)
            
            id_text = small_font.render(f"A{agent.id}", True, WHITE)
            screen.blit(id_text, id_text.get_rect(center=(agent_rect.centerx, agent_rect.centery - 15)))
            
            if agent.carrying_orders:
                carry_text = small_font.render(f"{len(agent.carrying_orders)}/{MAX_CARRY_PER_AGENT}",
                                              True, YELLOW)
                screen.blit(carry_text, carry_text.get_rect(center=(agent_rect.centerx, agent_rect.centery + 10)))
        
        # Stats
        stats_y = WINDOW_HEIGHT - 110
        stats_text = font.render(
            f'Total Delivered: {self.total_delivered} | Available: {len(self.available_orders)} | Step: {self.steps}/{self.max_steps}',
            True, WHITE)
        screen.blit(stats_text, (10, stats_y))
        
        stats_y += 35
        agent_stats = " | ".join([f"A{a.id}: Carrying {len(a.carrying_orders)}, Delivered {a.delivered_count}"
                                  for a in self.agents])
        screen.blit(small_font.render(agent_stats, True, CYAN), (10, stats_y))
        
        stats_y += 30
        legend = 'Green=Warehouse | Gray=Order | Colored+Yellow=Picked | Blue/Purple=Agents'
        screen.blit(small_font.render(legend, True, WHITE), (10, stats_y))
