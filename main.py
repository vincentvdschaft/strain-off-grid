from imagelib import Image
from storepari import (
    AxesSettings,
    CameraSettings,
    DimsSettings,
    GridSettings,
    NapariImage,
    ViewerSettings,
    ViewerState,
)

settings = ViewerSettings(
    dims=DimsSettings(ndisplay=2),
    axes=AxesSettings(visible=False, colored=True, labels=True),
    grid=GridSettings(enabled=False, stride=1),
    # camera=CameraSettings(zoom=2.0, mouse_pan=True),
)
image = Image.load("beamformed.hdf5").clip(-50, 0)
print(image.array[0, :4, :4])
print(image.limits)
image_layer = NapariImage(
    data=image.array,
    scale=image.scale,
    translate=image.translate,
    name="image",
    # visible=True,
    colormap="gray",
    contrast_limits=(-50, 0),
)

ViewerState(
    layers=[image_layer],
    settings=settings,
).to_hdf5("viewer_state.hdf5")
