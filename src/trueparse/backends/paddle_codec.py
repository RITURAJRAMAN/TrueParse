"""JSON-safe Paddle document observations, rendered through its upstream serializer."""

import base64
import copy
import io
import re


def encode_image(asset):
    if asset is None:
        return None
    buffer = io.BytesIO()
    asset["img"].save(buffer, format="PNG")
    return {
        "path": asset["path"],
        "size": list(asset["img"].size),
        "data_uri": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def decode_image(asset):
    from PIL import Image

    if asset.get("data_uri") is None:
        return None
    prefix = "data:image/png;base64,"
    if not asset["data_uri"].startswith(prefix):
        raise ValueError("Only embedded PNG assets are supported")
    if len(asset["data_uri"]) > 128 * 1024 * 1024:
        raise ValueError("Embedded image exceeds decode budget")
    content = base64.b64decode(asset["data_uri"][len(prefix) :], validate=True)
    with Image.open(io.BytesIO(content)) as image:
        return {"path": asset["path"], "img": image.copy()}


def snapshot_result(result):
    if getattr(result, "_markdown_postprocess", None) is not None:
        raise ValueError(
            "Document postprocessing must expose serializable configuration before enabling it"
        )
    payload = result.json["res"]
    extra = []
    for block in result["parsing_res_list"]:
        extra.append(
            {
                "image": encode_image(block.image),
                "drop_image_in_markdown": bool(getattr(block, "_drop_image_in_markdown", False)),
            }
        )
    snapshot = {
        "result": payload,
        "block_assets": extra,
        "images_in_doc": [encode_image(asset) for asset in result.get("imgs_in_doc", [])],
        "dropped_image_paths": list(getattr(result, "_dropped_markdown_image_paths", [])),
    }
    if restore_result(snapshot).markdown["markdown_texts"] != result.markdown["markdown_texts"]:
        raise ValueError("Paddle document serialization changed Markdown")
    return snapshot


def restore_result(snapshot):
    from paddlex.inference.pipelines.paddleocr_vl.result import PaddleOCRVLBlock, PaddleOCRVLResult

    data = copy.deepcopy(snapshot["result"])
    records = data["parsing_res_list"]
    if len(records) != len(snapshot["block_assets"]):
        raise ValueError("Paddle block/asset inventory mismatch")
    blocks = []
    for record, extra in zip(records, snapshot["block_assets"]):
        block = PaddleOCRVLBlock(
            record["block_label"],
            record["block_bbox"],
            record["block_content"],
            group_id=record.get("group_id"),
            polygon_points=record.get("block_polygon_points"),
            quad=record.get("block_quad"),
            global_block_id=record.get("global_block_id"),
            global_group_id=record.get("global_group_id"),
        )
        if extra.get("image"):
            block.image = decode_image(extra["image"])
        block._drop_image_in_markdown = extra.get("drop_image_in_markdown", False)
        blocks.append(block)
    data["parsing_res_list"] = blocks
    data["imgs_in_doc"] = [
        image for asset in snapshot["images_in_doc"] if (image := decode_image(asset)) is not None
    ]
    result = PaddleOCRVLResult(data)
    result._dropped_markdown_image_paths = set(snapshot["dropped_image_paths"])
    return result


def markdown_from_snapshot(snapshot, *, embed_images=True):
    value = restore_result(snapshot).markdown
    text = value["markdown_texts"]
    if embed_images:
        for path, image in value["markdown_images"].items():
            uri = encode_image({"path": path, "img": image})["data_uri"]
            text = (
                text.replace(f"]({path})", f"]({uri})")
                .replace(f'src="{path}"', f'src="{uri}"')
                .replace(f"src='{path}'", f"src='{uri}'")
            )
    else:
        assets = [
            extra["image"] for extra in snapshot["block_assets"] if extra.get("image")
        ] + snapshot["images_in_doc"]
        for asset in assets:
            path = re.escape(asset["path"])
            text = re.sub(r"!\[[^\]]*\]\(" + path + r"\)", "<!-- image -->", text)
            text = re.sub(r"<img\b[^>]*src=['\"]" + path + r"['\"][^>]*>", "<!-- image -->", text)
    return text


def omit_image_data(snapshot):
    result = copy.deepcopy(snapshot)
    for asset in [
        extra["image"] for extra in result["block_assets"] if extra.get("image")
    ] + result["images_in_doc"]:
        asset["data_uri"] = None
    return result
