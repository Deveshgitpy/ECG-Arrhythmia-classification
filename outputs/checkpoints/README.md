# ECG Arrhythmia Classification — Checkpoints

This directory stores saved model weights produced during training.

## Files Produced by Training

| Filename | Description |
|----------|-------------|
| `best_model.h5` | Best model checkpoint (highest val F1) |
| `final_model.h5` | Model at the final epoch |

## Loading a Saved Model

```python
from tensorflow import keras
from training.trainer import MacroF1Score

model = keras.models.load_model(
    'outputs/checkpoints/best_model.h5',
    custom_objects={'MacroF1Score': MacroF1Score},
)
```

## Notes
- Models are saved in Keras HDF5 (.h5) format
- Custom metric `MacroF1Score` must be provided when loading
- Checkpoints are NOT committed to git (see .gitignore)
- Train the model first: `bash scripts/train_model.sh`
