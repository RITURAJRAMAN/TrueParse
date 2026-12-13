"""Reconstruct GLM SDK Markdown from its ordered JSON regions and image assets."""

from .paddle_codec import encode_image


def markdown_from_snapshot(snapshot, *, embed_images=True, omit_images=False):
    counter = 0
    pages = []
    for page_index, regions in enumerate(snapshot["json_result"]):
        parts = []
        for region in regions:
            if region["label"] == "image":
                if omit_images:
                    continue
                path = region.get("image_path")
                if not path:
                    continue
                image = snapshot["images"].get(path)
                target = (
                    image["data_uri"] if embed_images and image and image.get("data_uri") else path
                )
                parts.append(f"![Image {page_index}-{counter}]({target})")
                counter += 1
            elif region.get("content"):
                parts.append(region["content"])
        pages.append("\n\n".join(parts))
    return "\n\n".join(pages)


def snapshot_result(result):
    snapshot = {
        "json_result": result.json_result,
        "raw_json_result": result.raw_json_result,
        "images": {
            f"imgs/{name}": encode_image({"path": f"imgs/{name}", "img": image})
            for name, image in (result.image_files or {}).items()
        },
    }
    if markdown_from_snapshot(snapshot, embed_images=False) != (result.markdown_result or ""):
        raise ValueError("GLM SDK Markdown cannot be reconstructed from its saved region graph")
    return snapshot
