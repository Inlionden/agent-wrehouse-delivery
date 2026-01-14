"""
Main entry point for Two-Agent Warehouse Delivery RL
"""
from src.train import fast_train_mode, visual_train_mode
from src.play import play_mode


def main():
    """Main menu"""
    print("=" * 70)
    print("2-AGENT WAREHOUSE DELIVERY (SEPARATE NETWORKS)")
    print("=" * 70)
    print("\n1. Fast Training Mode (No visualization)")
    print("2. Visual Training Mode (See training live)")
    print("3. Play Mode (Watch trained agents)")
    print("4. Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        try:
            episodes = int(input("Episodes (default 3000): ").strip() or "3000")
        except:
            episodes = 3000
        fast_train_mode(episodes)
    elif choice == "2":
        try:
            episodes = int(input("Episodes (default 3000): ").strip() or "3000")
        except:
            episodes = 3000
        visual_train_mode(episodes)
    elif choice == "3":
        play_mode()
    elif choice == "4":
        print("Goodbye!")
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
