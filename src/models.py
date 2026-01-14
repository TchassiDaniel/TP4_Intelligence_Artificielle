"""
This module contains the definitions for the deep learning model architectures,
including the 2D U-Net and the 3D Convolutional Network.
"""
from tensorflow import keras

# ==============================================================================
# 2D U-Net Model for Semantic Segmentation
# ==============================================================================

def conv_block(input_tensor, num_filters):
    """
    A block of two 3x3 convolutions, each followed by Batch Normalization
    and a ReLU activation function. This is the standard building block for U-Net.

    Args:
        input_tensor: The input tensor for the block.
        num_filters (int): The number of filters for the convolutional layers.

    Returns:
        Tensor: The output tensor after the two convolutional layers.
    """
    x = keras.layers.Conv2D(num_filters, (3, 3), padding='same')(input_tensor)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    
    x = keras.layers.Conv2D(num_filters, (3, 3), padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    
    return x

def build_unet(input_shape, num_classes, encoder_filters, bridge_filters):
    """
    Builds a programmatic U-Net model.

    This implementation uses loops to construct the encoder and decoder paths,
    making the architecture's depth and width easily configurable.

    Args:
        input_shape (tuple): The shape of the input images (H, W, C).
        num_classes (int): The number of output classes for segmentation.
        encoder_filters (list): A list of integers specifying the number of filters
                                for each block in the encoder path.
        bridge_filters (int): The number of filters for the bottleneck block.

    Returns:
        keras.Model: The compiled U-Net model.
    """
    inputs = keras.Input(input_shape)
    
    # Encoder Path (Contracting)
    skip_connections = []
    x = inputs
    for filters in encoder_filters:
        c = conv_block(x, filters)
        p = keras.layers.MaxPooling2D((2, 2))(c)
        skip_connections.append(c)
        x = p
        
    # Bridge / Bottleneck
    bridge = conv_block(x, bridge_filters)
    
    # Decoder Path (Expansive)
    # The decoder filters are the reverse of the encoder filters
    decoder_filters = encoder_filters[::-1]
    x = bridge
    for i, filters in enumerate(decoder_filters):
        u = keras.layers.Conv2DTranspose(filters, (2, 2), strides=(2, 2), padding='same')(x)
        # The skip connections are also retrieved in reverse order
        skip = skip_connections[-(i + 1)]
        u = keras.layers.Concatenate()([u, skip])
        d = conv_block(u, filters)
        x = d
        
    # Output Layer
    if num_classes == 1:
        activation = 'sigmoid'
    else:
        activation = 'softmax'
        
    outputs = keras.layers.Conv2D(num_classes, (1, 1), activation=activation)(x)
    
    model = keras.Model(inputs=[inputs], outputs=[outputs], name='U-Net_programmatic')
    
    return model

# ==============================================================================
# 3D Convolutional Model for Volumetric Data Classification
# ==============================================================================

def build_conv3d_classifier(input_shape, num_classes, filters, kernel_size, pool_size, dense_units, dropout):
    """
    Builds a simple 3D CNN for volumetric data classification.

    Args:
        input_shape (tuple): Shape of the input volumes (D, H, W, C).
        num_classes (int): Number of output classes.
        filters (list): List of filter numbers for each Conv3D block.
        kernel_size (list): Kernel dimensions for Conv3D layers.
        pool_size (list): Pool size for MaxPool3D layers.
        dense_units (int): Number of units in the Dense layer.
        dropout (float): Dropout rate.

    Returns:
        keras.Model: The compiled 3D CNN model.
    """
    inputs = keras.Input(input_shape)
    x = inputs
    
    # Feature extraction blocks
    for f in filters:
        x = keras.layers.Conv3D(f, tuple(kernel_size), activation='relu', padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.MaxPool3D(tuple(pool_size))(x)
        
    # Flatten and classify
    x = keras.layers.GlobalAveragePooling3D()(x)
    x = keras.layers.Dense(dense_units, activation='relu')(x)
    x = keras.layers.Dropout(dropout)(x)
    
    if num_classes == 1:
        activation = 'sigmoid'
    else:
        # For multi-class, ensure num_classes > 1
        activation = 'softmax' if num_classes > 1 else 'sigmoid'

    outputs = keras.layers.Dense(num_classes, activation=activation)(x)
    
    model = keras.Model(inputs, outputs, name='Conv3D_Classifier')
    return model
