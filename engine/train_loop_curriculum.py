import time
import os
import shutil
import csv
from rich.console import Console
from rich.panel import Panel
from run_self_play_curriculum import generate_self_play_data
from train_rl import train_candidate
from arena import run_arena

console = Console()

def run_alpha_zero_loop():
    console.print(Panel("[bold cyan]🚀 ALPHA-ZERO CURRICULUM OVERNIGHT PIPELINE INITIATED[/bold cyan]", border_style="cyan"))
    
    checkpoints_dir = '../training_data/checkpoints'
    os.makedirs(checkpoints_dir, exist_ok=True)
    
    csv_path = '../training_data/rl_metrics.csv'
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Generation', 'Timestamp', 'Arena_Win_Rate', 'Status'])

    # Find the current generation to resume from where it left off
    existing_gens = [int(f.split('_')[1].split('.')[0]) for f in os.listdir(checkpoints_dir) if f.startswith('gen_') and f.endswith('.pth')]
    generation = max(existing_gens) + 1 if existing_gens else 1
    
    champion_path = '../training_data/hex_resnet_lean_plus.pth'
    if os.path.exists(champion_path) and not os.path.exists(os.path.join(checkpoints_dir, 'gen_0.pth')):
        shutil.copy(champion_path, os.path.join(checkpoints_dir, 'gen_0.pth'))
    
    start_time_global = time.time()
    
    while True:
        elapsed = time.time() - start_time_global
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        
        console.rule(f"[bold magenta]🧠 GENERATION {generation} PIPELINE STARTING[/bold magenta]")
        console.print(f"[dim]Uptime: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}[/dim]")
        
        try:
            # 1. Self Play with Curriculum Injection (Passes generation #)
            console.print("\n[yellow]⏳ Phase 1: MCTS Self-Play Batch Generation...[/yellow]")
            generate_self_play_data(generation)
            
            # 2. Train Network
            console.print("\n[yellow]⏳ Phase 2: Neural Network Backpropagation...[/yellow]")
            success = train_candidate()
            if not success:
                console.print("[red]❌ Skipping Arena, Training failed.[/red]")
                continue
                
            # 3. Evaluate in Arena
            console.print("\n[yellow]⏳ Phase 3: Deathmatch Arena Evaluation...[/yellow]")
            crowned, win_rate = run_arena()
            
            status = "Rejected"
            if crowned:
                status = "Crowned"
                console.print(Panel(f"[bold green]🌟 A NEW STRONGER AI WAS BORN IN GENERATION {generation}! 🌟\nWin Rate: {win_rate*100:.1f}%[/bold green]", border_style="green"))
                checkpoint_path = os.path.join(checkpoints_dir, f'gen_{generation}.pth')
                shutil.copy(champion_path, checkpoint_path)
                console.print(f"[dim]💾 Snapshot saved to {checkpoint_path}[/dim]")
            else:
                console.print(f"[red]❌ Model Rejected. Win Rate: {win_rate*100:.1f}%. Needs >55% to crown.[/red]")
                
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([generation, time.strftime('%Y-%m-%d %H:%M:%S'), f"{win_rate:.3f}", status])
                
            generation += 1
            
            console.print("\n[dim]💤 Taking a 5-second nap to flush GPU/RAM context before next loop...[/dim]")
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            time.sleep(5)
            
        except KeyboardInterrupt:
            console.print("\n[bold red]🛑 Manual Override Detected. Shutting down cleanly.[/bold red]")
            break
        except Exception as e:
            console.print(f"\n[bold red]❌ FATAL ERROR IN GENERATION {generation}: {e}[/bold red]")
            console.print("[dim]Rebooting pipeline in 10 seconds to prevent total failure...[/dim]")
            time.sleep(10)

if __name__ == "__main__":
    run_alpha_zero_loop()
