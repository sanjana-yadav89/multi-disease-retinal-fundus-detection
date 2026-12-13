def get_gradcam_target_layer(model):
    return model.features[-1]

def get_gradcam_target_layers(model):
    return [model.features[-1]]
