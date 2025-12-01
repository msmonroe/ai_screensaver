#!/usr/bin/env python3
"""
AI Tensor Operation Visualizer - Screen Saver
Real-time visualization of actual tensor operations during neural network inference.
Designed to stress test GPU while creating mesmerizing visuals.
"""

import pygame
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import random
import time
from collections import deque
import pynvml

# Screen configuration
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
FPS = 60

# Particle system configuration
MAX_PARTICLES = 50000
PARTICLE_LIFETIME = 3.0  # seconds
PARTICLE_SPEED = 100.0

# Colors
COLOR_FP16 = (100, 200, 255)  # Blue for FP16 operations
COLOR_FP32 = (255, 150, 100)  # Orange for FP32 operations
COLOR_MATMUL = (255, 100, 255)  # Magenta for matrix multiply
COLOR_CONV = (100, 255, 100)  # Green for convolutions
COLOR_ATTENTION = (255, 255, 100)  # Yellow for attention
COLOR_SLIDER_BG = (60, 60, 60)
COLOR_SLIDER_FG = (100, 150, 255)
COLOR_SLIDER_HANDLE = (200, 200, 200)
COLOR_WARNING = (255, 200, 50)
COLOR_DANGER = (255, 80, 80)

# Safety limits
TEMP_WARNING = 75  # °C - Start warning
TEMP_THROTTLE = 80  # °C - Start reducing load
TEMP_CRITICAL = 85  # °C - Minimum load


@dataclass
class Particle:
    """Represents a single particle in the visualization"""
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    birth_time: float
    lifetime: float
    size: float
    op_type: str  # Type of operation this represents


class Slider:
    """A simple slider UI component"""
    
    def __init__(self, x: int, y: int, width: int, height: int, 
                 min_val: float, max_val: float, initial: float, label: str,
                 format_str: str = "{:.0f}"):
        self.rect = pygame.Rect(x, y, width, height)
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial
        self.label = label
        self.format_str = format_str
        self.dragging = False
        self.handle_radius = height // 2 + 2
        
    def get_handle_x(self) -> int:
        """Get the x position of the handle"""
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val)
        return int(self.rect.x + ratio * self.rect.width)
    
    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle mouse events, return True if value changed"""
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                handle_x = self.get_handle_x()
                handle_rect = pygame.Rect(
                    handle_x - self.handle_radius,
                    self.rect.y - 2,
                    self.handle_radius * 2,
                    self.rect.height + 4
                )
                if handle_rect.collidepoint(event.pos) or self.rect.collidepoint(event.pos):
                    self.dragging = True
                    return self._update_value(event.pos[0])
        
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.dragging = False
        
        elif event.type == pygame.MOUSEMOTION:
            if self.dragging:
                return self._update_value(event.pos[0])
        
        return False
    
    def _update_value(self, mouse_x: int) -> bool:
        """Update value based on mouse position"""
        old_value = self.value
        ratio = (mouse_x - self.rect.x) / self.rect.width
        ratio = max(0, min(1, ratio))
        self.value = self.min_val + ratio * (self.max_val - self.min_val)
        return self.value != old_value
    
    def render(self, screen, font):
        """Render the slider"""
        # Background track
        pygame.draw.rect(screen, COLOR_SLIDER_BG, self.rect, border_radius=3)
        
        # Filled portion
        handle_x = self.get_handle_x()
        filled_rect = pygame.Rect(self.rect.x, self.rect.y, 
                                   handle_x - self.rect.x, self.rect.height)
        pygame.draw.rect(screen, COLOR_SLIDER_FG, filled_rect, border_radius=3)
        
        # Handle
        pygame.draw.circle(screen, COLOR_SLIDER_HANDLE, 
                          (handle_x, self.rect.y + self.rect.height // 2),
                          self.handle_radius)
        
        # Label and value
        label_text = font.render(self.label, True, (255, 255, 255))
        value_text = font.render(self.format_str.format(self.value), True, (200, 200, 200))
        
        screen.blit(label_text, (self.rect.x, self.rect.y - 20))
        screen.blit(value_text, (self.rect.right - value_text.get_width(), self.rect.y - 20))


class SettingsPanel:
    """Settings panel with sliders for adjusting stress test parameters"""
    
    def __init__(self, x: int, y: int, width: int):
        self.x = x
        self.y = y
        self.width = width
        self.visible = True
        self.collapsed = False
        
        slider_width = width - 40
        slider_height = 8
        slider_x = x + 20
        spacing = 60
        
        current_y = y + 40
        
        # Stress level slider (combines multiple factors)
        self.stress_slider = Slider(
            slider_x, current_y, slider_width, slider_height,
            min_val=1, max_val=10, initial=5,
            label="Stress Level", format_str="{:.0f}"
        )
        current_y += spacing
        
        # Batch size slider
        self.batch_slider = Slider(
            slider_x, current_y, slider_width, slider_height,
            min_val=1, max_val=32, initial=16,
            label="Batch Size", format_str="{:.0f}"
        )
        current_y += spacing
        
        # Inferences per frame slider
        self.inferences_slider = Slider(
            slider_x, current_y, slider_width, slider_height,
            min_val=1, max_val=16, initial=4,
            label="Inferences/Frame", format_str="{:.0f}"
        )
        current_y += spacing
        
        # Particle intensity slider
        self.particle_slider = Slider(
            slider_x, current_y, slider_width, slider_height,
            min_val=0.1, max_val=2.0, initial=1.0,
            label="Particle Intensity", format_str="{:.1f}x"
        )
        current_y += spacing
        
        # Temperature limit slider
        self.temp_limit_slider = Slider(
            slider_x, current_y, slider_width, slider_height,
            min_val=60, max_val=85, initial=80,
            label="Temp Limit (°C)", format_str="{:.0f}°C"
        )
        
        self.sliders = [
            self.stress_slider,
            self.batch_slider,
            self.inferences_slider,
            self.particle_slider,
            self.temp_limit_slider,
        ]
        
        self.height = current_y - y + 60
        
    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle events for all sliders"""
        if not self.visible or self.collapsed:
            # Check for toggle
            if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                self.collapsed = not self.collapsed
                return True
            return False
        
        if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
            self.collapsed = not self.collapsed
            return True
            
        changed = False
        for slider in self.sliders:
            if slider.handle_event(event):
                changed = True
                # Sync stress level with other sliders if stress slider changed
                if slider == self.stress_slider:
                    self._apply_stress_level()
        return changed
    
    def _apply_stress_level(self):
        """Apply stress level to other sliders"""
        level = self.stress_slider.value
        # Map stress level 1-10 to reasonable ranges
        self.batch_slider.value = max(1, min(32, int(level * 3)))
        self.inferences_slider.value = max(1, min(16, int(level * 1.5)))
        self.particle_slider.value = 0.5 + (level / 10) * 1.5
    
    def get_settings(self) -> dict:
        """Get current settings values"""
        return {
            'batch_size': int(self.batch_slider.value),
            'inferences_per_frame': int(self.inferences_slider.value),
            'particle_intensity': self.particle_slider.value,
            'temp_limit': int(self.temp_limit_slider.value),
        }
    
    def render(self, screen, font):
        """Render the settings panel"""
        if not self.visible:
            return
            
        if self.collapsed:
            # Just show a hint to expand
            hint = font.render("Press TAB for settings", True, (150, 150, 150))
            screen.blit(hint, (self.x, self.y))
            return
        
        # Panel background
        panel_rect = pygame.Rect(self.x - 10, self.y - 10, 
                                  self.width + 20, self.height + 20)
        pygame.draw.rect(screen, (30, 30, 30, 200), panel_rect, border_radius=10)
        pygame.draw.rect(screen, (80, 80, 80), panel_rect, width=1, border_radius=10)
        
        # Title
        title = font.render("Settings (TAB to hide)", True, (255, 255, 255))
        screen.blit(title, (self.x, self.y))
        
        # Render all sliders
        for slider in self.sliders:
            slider.render(screen, font)


class ParticleSystem:
    """Manages the particle visualization system"""
    
    def __init__(self):
        self.particles: List[Particle] = []
        self.operation_zones = self._create_operation_zones()
        self.intensity_multiplier = 1.0
    
    def _create_operation_zones(self):
        """Create visual zones for different operation types"""
        return {
            'input': (SCREEN_WIDTH * 0.1, SCREEN_HEIGHT * 0.5),
            'matmul': (SCREEN_WIDTH * 0.3, SCREEN_HEIGHT * 0.5),
            'activation': (SCREEN_WIDTH * 0.5, SCREEN_HEIGHT * 0.5),
            'attention': (SCREEN_WIDTH * 0.7, SCREEN_HEIGHT * 0.5),
            'output': (SCREEN_WIDTH * 0.9, SCREEN_HEIGHT * 0.5),
        }
    
    def emit_operation(self, op_type: str, intensity: float, dtype: torch.dtype):
        """Emit particles for a tensor operation"""
        current_time = time.time()
        
        # Determine color based on operation and dtype
        if 'matmul' in op_type or 'linear' in op_type:
            base_color = COLOR_MATMUL
            zone = self.operation_zones['matmul']
        elif 'conv' in op_type:
            base_color = COLOR_CONV
            zone = self.operation_zones['matmul']
        elif 'attention' in op_type or 'attn' in op_type:
            base_color = COLOR_ATTENTION
            zone = self.operation_zones['attention']
        else:
            base_color = COLOR_FP16 if dtype == torch.float16 else COLOR_FP32
            zone = self.operation_zones['activation']
        
        # Number of particles based on operation intensity and multiplier
        num_particles = int(intensity * 100 * self.intensity_multiplier)
        
        for _ in range(min(num_particles, 500)):  # Cap per operation
            if len(self.particles) >= MAX_PARTICLES:
                break
            
            # Add randomness to spawn position
            x = zone[0] + random.gauss(0, 50)
            y = zone[1] + random.gauss(0, 50)
            
            # Velocity towards next zone
            angle = random.uniform(0, 2 * np.pi)
            speed = PARTICLE_SPEED * random.uniform(0.5, 1.5)
            vx = np.cos(angle) * speed
            vy = np.sin(angle) * speed
            
            # Add directional flow
            if zone == self.operation_zones['input']:
                vx += PARTICLE_SPEED * 0.5
            
            particle = Particle(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                color=base_color,
                birth_time=current_time,
                lifetime=PARTICLE_LIFETIME * random.uniform(0.8, 1.2),
                size=random.uniform(2, 5),
                op_type=op_type
            )
            self.particles.append(particle)
    
    def update(self, dt: float):
        """Update all particles"""
        current_time = time.time()
        
        # Update existing particles
        updated_particles = []
        for p in self.particles:
            age = current_time - p.birth_time
            
            # Remove dead particles
            if age > p.lifetime:
                continue
            
            # Update position
            p.x += p.vx * dt
            p.y += p.vy * dt
            
            # Add slight turbulence
            p.vx += random.gauss(0, 10)
            p.vy += random.gauss(0, 10)
            
            # Apply damping
            p.vx *= 0.99
            p.vy *= 0.99
            
            # Wrap around screen edges
            if p.x < 0:
                p.x = SCREEN_WIDTH
            if p.x > SCREEN_WIDTH:
                p.x = 0
            if p.y < 0:
                p.y = SCREEN_HEIGHT
            if p.y > SCREEN_HEIGHT:
                p.y = 0
            
            updated_particles.append(p)
        
        self.particles = updated_particles
    
    def render(self, screen):
        """Render all particles to screen"""
        current_time = time.time()
        
        for p in self.particles:
            age = current_time - p.birth_time
            alpha = max(0, 1.0 - (age / p.lifetime))
            
            # Fade color based on age
            color = tuple(int(c * alpha) for c in p.color)
            
            # Draw particle
            pos = (int(p.x), int(p.y))
            size = int(p.size * alpha)
            if size > 0:
                pygame.draw.circle(screen, color, pos, size)


class StressTestModel(nn.Module):
    """A neural network designed to stress test the GPU with various operations"""
    
    def __init__(self, hidden_size=2048, num_layers=6):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(512, hidden_size)
        
        # Transformer-like layers with various operations
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'linear1': nn.Linear(hidden_size, hidden_size * 4),
                'linear2': nn.Linear(hidden_size * 4, hidden_size),
                'norm': nn.LayerNorm(hidden_size),
                'attention': nn.MultiheadAttention(hidden_size, num_heads=16, batch_first=True),
            })
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size, 512)
        
    def forward(self, x):
        """Forward pass with various tensor operations"""
        operations = []
        
        # Input projection
        x = self.input_proj(x)
        operations.append(('linear_input', x.numel(), x.dtype))
        
        # Process through layers
        for i, layer in enumerate(self.layers):
            # Self-attention
            attn_out, _ = layer['attention'](x, x, x)
            operations.append((f'attention_{i}', attn_out.numel(), attn_out.dtype))
            x = x + attn_out
            
            # Feed-forward network
            residual = x
            x = layer['linear1'](x)
            operations.append((f'matmul_ff1_{i}', x.numel(), x.dtype))
            
            x = torch.nn.functional.gelu(x)
            operations.append((f'activation_{i}', x.numel(), x.dtype))
            
            x = layer['linear2'](x)
            operations.append((f'matmul_ff2_{i}', x.numel(), x.dtype))
            
            x = layer['norm'](x + residual)
            operations.append((f'norm_{i}', x.numel(), x.dtype))
        
        # Output projection
        x = self.output_proj(x)
        operations.append(('linear_output', x.numel(), x.dtype))
        
        return x, operations


class GPUMonitor:
    """Monitor GPU statistics with safety features"""
    
    def __init__(self):
        self.history_size = 100
        self.utilization_history = deque(maxlen=self.history_size)
        self.power_history = deque(maxlen=self.history_size)
        self.temp_history = deque(maxlen=self.history_size)
        self.gpu_handle = None
        self.monitoring_enabled = False
        self.throttle_factor = 1.0  # 1.0 = no throttle, 0.0 = full throttle
        self.temp_limit = TEMP_THROTTLE
        
        # Initialize NVML fresh (after PyTorch may have initialized CUDA)
        try:
            pynvml.nvmlInit()
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.monitoring_enabled = True
        except Exception as e:
            print(f"Warning: GPU monitoring unavailable: {e}")
    
    def get_current_temp(self) -> Optional[int]:
        """Get current GPU temperature"""
        if self.temp_history:
            return self.temp_history[-1]
        return None
        
    def update(self):
        """Update GPU statistics and calculate throttle factor"""
        if not self.monitoring_enabled or self.gpu_handle is None:
            return
        
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
            power = pynvml.nvmlDeviceGetPowerUsage(self.gpu_handle) / 1000.0  # Convert to watts
            temp = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
            
            self.utilization_history.append(util.gpu)
            self.power_history.append(power)
            self.temp_history.append(temp)
            
            # Calculate throttle factor based on temperature
            if temp >= TEMP_CRITICAL:
                self.throttle_factor = 0.1  # Minimum load
            elif temp >= self.temp_limit:
                # Linear interpolation between temp_limit and critical
                ratio = (temp - self.temp_limit) / (TEMP_CRITICAL - self.temp_limit)
                self.throttle_factor = max(0.1, 1.0 - ratio * 0.9)
            else:
                self.throttle_factor = 1.0
                
        except Exception as e:
            pass
    
    def render(self, screen, font, particle_count, settings_panel_height=0):
        """Render GPU statistics to screen"""
        y_offset = 10
        line_height = 25
        
        if self.monitoring_enabled and self.utilization_history:
            # Current stats
            util = self.utilization_history[-1]
            power = self.power_history[-1]
            temp = self.temp_history[-1]
            
            # Determine temperature color
            if temp >= TEMP_CRITICAL:
                temp_color = COLOR_DANGER
            elif temp >= TEMP_WARNING:
                temp_color = COLOR_WARNING
            else:
                temp_color = (100, 255, 100)  # Green
            
            stats = [
                (f"GPU Utilization: {util}%", (255, 255, 255)),
                (f"Power Draw: {power:.1f}W", (255, 255, 255)),
                (f"Temperature: {temp}°C", temp_color),
                (f"Particles: {particle_count:,}", (255, 255, 255)),
            ]
            
            # Show throttle warning if active
            if self.throttle_factor < 1.0:
                throttle_pct = int((1.0 - self.throttle_factor) * 100)
                stats.append((f"!! THROTTLED: -{throttle_pct}% (temp protection)", COLOR_WARNING))
        else:
            stats = [
                (f"Particles: {particle_count:,}", (255, 255, 255)),
            ]
        
        for i, (stat, color) in enumerate(stats):
            text = font.render(stat, True, color)
            screen.blit(text, (10, y_offset + i * line_height))
    
    def shutdown(self):
        """Cleanup NVML"""
        if self.monitoring_enabled:
            try:
                pynvml.nvmlShutdown()
            except:
                pass


def main():
    """Main screensaver loop"""
    global particle_system
    
    # Initialize Pygame
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("AI Tensor Visualization - GPU Stress Test")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 24)
    
    # Initialize systems
    particle_system = ParticleSystem()
    gpu_monitor = GPUMonitor()
    settings_panel = SettingsPanel(SCREEN_WIDTH - 320, 150, 300)
    
    # Check for CUDA
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available! This will run on CPU (slow)")
        device = torch.device('cpu')
    else:
        device = torch.device('cuda')
        print(f"Running on: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")
    
    # Create model and move to GPU
    model = StressTestModel(hidden_size=1536, num_layers=6).to(device)
    
    # Use mixed precision for maximum stress
    use_fp16 = torch.cuda.is_available()
    if use_fp16:
        model = model.half()
        print("Using FP16 (half precision) for maximum throughput")
    
    # Default settings
    seq_length = 384
    input_dim = 512
    
    running = True
    inference_counter = 0
    last_inference_time = time.time()
    
    print("\nScreensaver started!")
    print("Press TAB to show/hide settings panel")
    print("Press ESC to exit")
    print("\n** Safety features enabled - GPU will auto-throttle at high temperatures **")
    
    while running:
        dt = clock.tick(FPS) / 1000.0  # Delta time in seconds
        
        # Get current settings
        settings = settings_panel.get_settings()
        batch_size = settings['batch_size']
        inferences_per_frame = settings['inferences_per_frame']
        particle_system.intensity_multiplier = settings['particle_intensity']
        gpu_monitor.temp_limit = settings['temp_limit']
        
        # Apply throttle factor from GPU monitor
        effective_inferences = max(1, int(inferences_per_frame * gpu_monitor.throttle_factor))
        
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
            
            # Let settings panel handle events
            settings_panel.handle_event(event)
        
        # Run inference continuously to stress GPU
        for _ in range(effective_inferences):
            try:
                # Generate random input
                if use_fp16:
                    input_data = torch.randn(batch_size, seq_length, input_dim, 
                                            dtype=torch.float16, device=device)
                else:
                    input_data = torch.randn(batch_size, seq_length, input_dim, device=device)
                
                # Forward pass
                with torch.amp.autocast('cuda', enabled=use_fp16):
                    output, operations = model(input_data)
                
                # Emit particles for each operation
                for op_name, num_elements, dtype in operations:
                    intensity = min(1.0, num_elements / 10_000_000)  # Normalize
                    particle_system.emit_operation(op_name, intensity, dtype)
                
                inference_counter += 1
                
            except Exception as e:
                print(f"Inference error: {e}")
                break
        
        # Force GPU sync to ensure work is done
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Update systems
        particle_system.update(dt)
        gpu_monitor.update()
        
        # Render
        screen.fill((0, 0, 0))  # Clear screen
        
        # Draw connection lines between operation zones
        for i, zone_pair in enumerate(zip(
            list(particle_system.operation_zones.values())[:-1],
            list(particle_system.operation_zones.values())[1:]
        )):
            start, end = zone_pair
            pygame.draw.line(screen, (40, 40, 40), start, end, 2)
        
        # Render particles
        particle_system.render(screen)
        
        # Render stats
        gpu_monitor.render(screen, font, len(particle_system.particles))
        
        # Render settings panel
        settings_panel.render(screen, font)
        
        # Render inference counter
        current_time = time.time()
        if current_time - last_inference_time >= 1.0:
            fps_text = f"Inferences/sec: {inference_counter}"
            inference_counter = 0
            last_inference_time = current_time
        else:
            fps_text = f"Inferences/sec: {inference_counter}"
        
        text = font.render(fps_text, True, (255, 255, 255))
        screen.blit(text, (10, SCREEN_HEIGHT - 30))
        
        pygame.display.flip()
    
    # Cleanup
    gpu_monitor.shutdown()
    pygame.quit()
    print("\nScreensaver stopped.")


if __name__ == "__main__":
    main()
