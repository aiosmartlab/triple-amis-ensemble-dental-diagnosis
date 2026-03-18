

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import (
    DenseNet121,
    EfficientNetB0,
    EfficientNetB1,
)

from utils import config


def _build_cnn_model(base_model, num_classes, freeze_base=True):
    """Attach a classification head to a pretrained base model."""
    if freeze_base:
        for layer in base_model.layers:
            layer.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model


def build_densenet121(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = DenseNet121(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_cnn_model(base, num_classes, freeze_base)


def build_efficientnetb0(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_cnn_model(base, num_classes, freeze_base)


def build_efficientnetb1(num_classes=None, freeze_base=True):
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_DEFAULT, 3)
    base = EfficientNetB1(weights="imagenet", include_top=False, input_shape=input_shape)
    return _build_cnn_model(base, num_classes, freeze_base)


def build_vit_base(num_classes=None, freeze_base=False):
    """Build Vision Transformer (ViT-Base) model.

    Since Keras doesn't include a built-in ViT, we construct a simplified
    ViT-Base architecture with patch embedding and transformer encoder blocks.

    ViT-Base config: patch_size=16, hidden_dim=768, num_heads=12, num_layers=12
    """
    num_classes = num_classes or config.NUM_CLASSES
    input_shape = (*config.IMG_SIZE_VIT, 3)
    patch_size = 16
    hidden_dim = 768
    num_heads = 12
    num_layers = 12
    mlp_dim = 3072
    num_patches = (input_shape[0] // patch_size) * (input_shape[1] // patch_size)

    inputs = layers.Input(shape=input_shape)

    # Patch embedding
    patches = layers.Conv2D(
        hidden_dim, kernel_size=patch_size, strides=patch_size, padding="valid"
    )(inputs)
    patches = layers.Reshape((num_patches, hidden_dim))(patches)

    # Class token
    class_token = tf.Variable(
        tf.random.normal([1, 1, hidden_dim], stddev=0.02), trainable=True, name="cls_token"
    )
    class_tokens = tf.broadcast_to(class_token, [tf.shape(patches)[0], 1, hidden_dim])
    patches = layers.Concatenate(axis=1)([class_tokens, patches])

    # Positional embedding
    num_positions = num_patches + 1
    pos_embedding = layers.Embedding(
        input_dim=num_positions, output_dim=hidden_dim
    )(tf.range(num_positions))
    patches = patches + pos_embedding

    # Transformer encoder blocks
    for _ in range(num_layers):
        # Layer Normalization + Multi-Head Self-Attention
        x1 = layers.LayerNormalization(epsilon=1e-6)(patches)
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=hidden_dim // num_heads, dropout=0.1
        )(x1, x1)
        patches = layers.Add()([attention_output, patches])

        # Layer Normalization + MLP
        x2 = layers.LayerNormalization(epsilon=1e-6)(patches)
        x2 = layers.Dense(mlp_dim, activation="gelu")(x2)
        x2 = layers.Dropout(0.1)(x2)
        x2 = layers.Dense(hidden_dim)(x2)
        x2 = layers.Dropout(0.1)(x2)
        patches = layers.Add()([x2, patches])

    # Classification head
    patches = layers.LayerNormalization(epsilon=1e-6)(patches)
    cls_output = patches[:, 0]  # Use class token
    cls_output = layers.Dense(256, activation="relu")(cls_output)
    cls_output = layers.Dropout(0.5)(cls_output)
    output = layers.Dense(num_classes, activation="softmax")(cls_output)

    model = Model(inputs=inputs, outputs=output, name="ViT-Base")
    return model


# Registry: maps model name -> builder function
MODEL_BUILDERS = {
    "DenseNet121": build_densenet121,
    "EfficientNetB0": build_efficientnetb0,
    "EfficientNetB1": build_efficientnetb1,
    "ViT-Base": build_vit_base,
}


def build_model(model_name: str, num_classes=None, freeze_base=True):
    """Build a model by name."""
    if model_name not in MODEL_BUILDERS:
        raise ValueError(
            f"Unknown model: {model_name}. Choose from {list(MODEL_BUILDERS.keys())}"
        )
    return MODEL_BUILDERS[model_name](num_classes, freeze_base)
