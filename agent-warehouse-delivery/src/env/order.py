"""
Order and DeliveryAgent classes for warehouse delivery environment
"""
import random
from src.config import MAX_CARRY_PER_AGENT, RED, ORANGE, PINK


class Order:
    """Represents a delivery order in the warehouse"""
    def __init__(self, order_id, delivery_x, delivery_y):
        self.id = order_id
        self.delivery_x = delivery_x
        self.delivery_y = delivery_y
        self.picked_by = None
        self.color = random.choice([RED, ORANGE, PINK])


class DeliveryAgent:
    """Represents a delivery agent in the warehouse"""
    def __init__(self, agent_id, start_x, start_y, color):
        self.id = agent_id
        self.x = start_x
        self.y = start_y
        self.color = color
        self.carrying_orders = []
        self.delivered_count = 0
    
    def can_carry_more(self):
        """Check if agent can carry more orders"""
        return len(self.carrying_orders) < MAX_CARRY_PER_AGENT
    
    def pickup_order(self, order):
        """Pick up an order if capacity allows"""
        if self.can_carry_more():
            order.picked_by = self.id
            self.carrying_orders.append(order)
            return True
        return False
    
    def deliver_order(self, order):
        """Deliver an order"""
        if order in self.carrying_orders:
            self.carrying_orders.remove(order)
            self.delivered_count += 1
            return True
        return False
