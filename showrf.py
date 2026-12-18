import h5py
import matplotlib.pyplot as plt

with h5py.File("source/phantom_ischemic.hdf5", "r") as f:
    # Access the dataset
    data = f["/tracks/track_0/data/raw_data"][:]
    print(data.shape)

ax0 = 32
span = 128
data = data[0, :, ax0 : ax0 + span, :, 0]


def apply_viridis(data):
    vmax = data.max()
    vmin = -vmax
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.viridis
    return cmap(norm(data))


plt.imsave("image.svg", apply_viridis(data[0]))
exit(0)

apply_viridis(data)
fig, ax = plt.subplots()
for i in range(data.shape[0]):
    print(f"Processing frame {i + 1}/{data.shape[0]}")
    img = apply_viridis(data[i])
    shape = img.shape
    offset_x, offset_y = -12, -6
    extent = (
        offset_x * i,
        offset_x * i + shape[1],
        offset_y * i,
        offset_y * i + shape[0],
    )
    ax.imshow(
        img,
        extent=extent,
        origin="lower",
    )
    print(extent)
    ax.axis("off")
ax.autoscale_view()
plt.savefig("image.svg", bbox_inches="tight", pad_inches=0)
