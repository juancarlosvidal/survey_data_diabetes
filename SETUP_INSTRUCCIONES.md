# Instrucciones de Configuración - Proyecto Diabi

## Para Mac ARM (M1/M2/M3)

### 1. Crear el entorno conda

```bash
# Opción A: Crear entorno e instalar todo de una vez (RECOMENDADO)
conda create -n diabi python=3.10 pytorch torchvision torchaudio numpy pandas scipy scikit-learn matplotlib seaborn jupyter jupyterlab notebook imbalanced-learn statsmodels -c pytorch -y

# Opción B: Paso por paso
conda create -n diabi python=3.10 -y
conda activate diabi
conda install pytorch torchvision torchaudio -c pytorch -y
conda install numpy pandas scipy scikit-learn matplotlib seaborn -y
conda install jupyter jupyterlab notebook -y
conda install imbalanced-learn statsmodels -y
```

### 2. Activar el entorno

```bash
conda activate diabi
```

### 3. Verificar la instalación

```bash
# Verificar que todo esté instalado correctamente
python check_device.py
```

Este script mostrará:
- Versión de PyTorch
- Si MPS (GPU de Apple) está disponible
- Qué dispositivo se está usando (MPS, CUDA o CPU)
- Una prueba rápida de operaciones con tensores

### 4. Verificación rápida de paquetes

```bash
python -c "import torch; import numpy; import pandas; import sklearn; print('✓ Todos los paquetes instalados correctamente')"
```

## Soporte de GPU en Mac ARM

El código ha sido modificado para soportar automáticamente:
- **MPS** (Metal Performance Shaders) - GPU de Apple en Mac ARM
- **CUDA** - GPU NVIDIA
- **CPU** - Como alternativa

La función `get_device()` en [utils.py](utils.py) detecta automáticamente el mejor dispositivo disponible.

## Archivos modificados

Los siguientes archivos han sido actualizados para usar detección automática de dispositivo:
- [utils.py](utils.py) - Función `get_device()` agregada
- [train.py](train.py)
- [test_sim.py](test_sim.py)
- [test_real.py](test_real.py)
- [models.py](models.py)

## Uso

Una vez configurado el entorno:

```bash
# Activar entorno
conda activate diabi

# Ejecutar tests
python test_sim.py
python test_real.py

# O usar Jupyter notebooks
jupyter notebook
```

## Desactivar el entorno

```bash
conda deactivate
```

## Eliminar el entorno (si es necesario)

```bash
conda env remove -n diabi
```
