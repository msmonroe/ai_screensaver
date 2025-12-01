# AI Tensor Visualization Screensaver

A GPU stress-test screensaver that visualizes real tensor operations during neural network inference. Features an interactive settings panel with adjustable stress levels and built-in safety features to protect your GPU.

## What It Does

- Runs continuous neural network inference on your GPU
- Captures actual tensor operations (matrix multiplications, attention, activations)
- Visualizes each operation as flowing particles in real-time
- Monitors and displays GPU utilization, power draw, and temperature
- **Auto-throttles when GPU gets too hot** to prevent damage
- Designed to stress test your GPU while looking beautiful

## Features

- **Real AI Workload**: Runs a 6-layer transformer-style model continuously
- **FP16 Optimization**: Uses half-precision for maximum throughput
- **50,000+ Particles**: Massively parallel particle system
- **Live GPU Monitoring**: Real-time stats from NVIDIA Management Library
- **Interactive Settings Panel**: Adjust stress levels in real-time with sliders
- **Safety Features**: Auto-throttle based on temperature limits
- **Color-Coded Operations**:
  - Magenta: Matrix multiplications
  - Yellow: Attention operations
  - Green: Convolutions
  - Blue/Orange: FP16/FP32 operations

## Installation

```bash
# Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA support
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install pygame numpy nvidia-ml-py3
```

Or install all at once:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Running

```bash
# Activate virtual environment first
source .venv/bin/activate

# Run the screensaver
python ai_screensaver.py
```

## Controls

| Key | Action |
|-----|--------|
| **TAB** | Show/hide settings panel |
| **ESC** | Exit screensaver |
| **Mouse** | Drag sliders to adjust settings |

## Settings Panel

Press **TAB** to access the interactive settings panel:

- **Stress Level** (1-10): Master control that adjusts batch size and inferences together
- **Batch Size** (1-32): Number of samples per inference batch
- **Inferences/Frame** (1-16): How many inferences to run per render frame
- **Particle Intensity** (0.1x-2.0x): Visual particle density multiplier
- **Temp Limit** (60-85°C): Temperature threshold for auto-throttling

## Safety Features

The screensaver includes built-in GPU protection:

- **Temperature Monitoring**: Real-time GPU temperature display
- **Color-coded warnings**:
  - 🟢 Green (< 75°C): Normal operation
  - 🟡 Yellow (75-80°C): Warning
  - 🔴 Red (> 85°C): Critical
- **Auto-throttle**: Automatically reduces GPU load when temperature exceeds your set limit
- **Throttle indicator**: Shows reduction percentage when active

## GPU Monitoring Display

The screensaver shows (top-left corner):
- GPU utilization percentage
- Power draw in watts
- Temperature in Celsius (color-coded)
- Active particle count
- Throttle status (when active)
- Inferences per second (bottom-left)

## Default Model Configuration

- Hidden size: 1536
- Transformer layers: 6
- Sequence length: 384
- Default batch size: 16 (adjustable via slider)
- Default inferences/frame: 4 (adjustable via slider)

## Customization

Edit constants in `ai_screensaver.py`:

```python
# Screen settings
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
FPS = 60

# Particle settings
MAX_PARTICLES = 50000
PARTICLE_LIFETIME = 3.0
PARTICLE_SPEED = 100.0

# Safety limits
TEMP_WARNING = 75   # °C - Yellow warning
TEMP_THROTTLE = 80  # °C - Start throttling
TEMP_CRITICAL = 85  # °C - Maximum throttle
```

## Troubleshooting

**"CUDA not available"**: Install PyTorch with CUDA support:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

**"externally-managed-environment" error**: Use a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**GPU monitoring unavailable**: Ensure nvidia-ml-py3 is installed:
```bash
pip install nvidia-ml-py3
```

**CUDA out of memory**: Reduce stress level or batch size using the settings panel

**Low FPS**: Reduce particle intensity or stress level

**GPU too hot**: The auto-throttle should handle this, but you can also:
- Lower the temperature limit slider
- Reduce stress level
- Improve case airflow

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support
- CUDA 12.1 compatible drivers
- ~2-4 GB VRAM (depending on stress level)

## License

MIT License - Feel free to modify and share!

## Safety Notice

While this screensaver includes safety features, always monitor your GPU temperature. Extended stress testing can:
- Increase power consumption
- Generate heat
- Reduce component lifespan if cooling is inadequate

The auto-throttle feature will reduce load when temperatures are high, but proper cooling is still important.

Enjoy watching your AI hardware work!
