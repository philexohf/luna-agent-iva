from PIL import Image, ImageDraw, ImageFilter

from luna_industrial.industrial.vision.imaging import image_quality


def test_flat_fields_and_tiny_images_are_not_diagnosed_as_blurred():
    for level, hint in [(0, "偏暗"), (255, "偏亮"), (120, None)]:
        q = image_quality(Image.new("L", (64, 64), level))
        assert q["highlight"] is None and q["focus"] is None
        if hint:
            assert len(q["hints"]) == 1 and hint in q["hints"][0]
        else:
            assert not q["hints"]
    assert image_quality(Image.new("L", (1, 5000)))["analysis_size"] == [1, 512]


def test_focus_compares_same_edge_and_blurred_copy():
    image = Image.new("L", (120, 96), 30)
    ImageDraw.Draw(image).rectangle((31, 12, 75, 60), fill=180)
    sharp = image_quality(image)
    blurred = image_quality(image.filter(ImageFilter.GaussianBlur(4)))
    assert sharp["focus"] > blurred["focus"]
    assert not any("模糊" in h for h in sharp["hints"])
    assert any("模糊" in h for h in blurred["hints"])


def test_highlight_uses_largest_patch_and_original_coordinates():
    image = Image.new("L", (1024, 512), 120)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 31, 31), fill=255)
    draw.rectangle((512, 384, 639, 511), fill=255)
    q = image_quality(image)
    assert q["analysis_size"] == [512, 256]
    assert q["highlight"]["bbox"] == [512, 384, 128, 128]
    assert q["highlight"]["fraction"] == .03125
    assert q["bright_fraction"] > q["highlight"]["fraction"]
