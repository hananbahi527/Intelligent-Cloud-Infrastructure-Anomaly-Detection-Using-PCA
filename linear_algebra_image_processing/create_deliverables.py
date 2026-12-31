"""Build the editable academic deliverables with the Python standard library."""

from __future__ import annotations

import re
import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).parent
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}
for prefix, uri in NS.items():
    if prefix != "rel":
        ET.register_namespace(prefix, uri)


def tag(prefix: str, local: str) -> str:
    return f"{{{NS[prefix]}}}{local}"


def xml_bytes(element: ET.Element) -> bytes:
    return ET.tostring(element, encoding="utf-8", xml_declaration=True)


def clean_inline(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    return text.strip()


def image_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Expected a PNG image: {path}")
    return struct.unpack(">II", header[16:24])


def parse_report() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for line in (ROOT / "report.md").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if match:
                items.append(("image", match.group(2)))
        elif stripped.startswith("# "):
            items.append(("title", clean_inline(stripped[2:])))
        elif stripped.startswith("## "):
            items.append(("heading", clean_inline(stripped[3:])))
        elif stripped.startswith("### "):
            items.append(("subheading", clean_inline(stripped[4:])))
        elif stripped.startswith("- "):
            items.append(("bullet", clean_inline(stripped[2:])))
        elif stripped.startswith("\\[") or stripped.startswith("\\]"):
            continue
        else:
            items.append(("text", clean_inline(stripped)))
    return items


def word_paragraph(parent: ET.Element, text: str, style: str = "Normal", bullet: bool = False) -> None:
    paragraph = ET.SubElement(parent, tag("w", "p"))
    ppr = ET.SubElement(paragraph, tag("w", "pPr"))
    style_node = ET.SubElement(ppr, tag("w", "pStyle"))
    style_node.set(tag("w", "val"), style)
    if bullet:
        run = ET.SubElement(paragraph, tag("w", "r"))
        ET.SubElement(run, tag("w", "t")).text = "• " + text
    else:
        run = ET.SubElement(paragraph, tag("w", "r"))
        text_node = ET.SubElement(run, tag("w", "t"))
        text_node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        text_node.text = text


def word_picture(parent: ET.Element, rel_id: str, path: Path, caption: str) -> None:
    width, height = image_dimensions(path)
    cx = 5_850_000
    cy = round(cx * height / width)
    paragraph = ET.SubElement(parent, tag("w", "p"))
    run = ET.SubElement(paragraph, tag("w", "r"))
    drawing = ET.SubElement(run, tag("w", "drawing"))
    inline = ET.SubElement(drawing, tag("wp", "inline"), {"distT": "0", "distB": "0", "distL": "0", "distR": "0"})
    ET.SubElement(inline, tag("wp", "extent"), {"cx": str(cx), "cy": str(cy)})
    ET.SubElement(inline, tag("wp", "docPr"), {"id": "1", "name": path.name, "descr": caption})
    frame = ET.SubElement(inline, tag("wp", "cNvGraphicFramePr"))
    ET.SubElement(frame, tag("a", "graphicFrameLocks"), {"noChangeAspect": "1"})
    graphic = ET.SubElement(inline, tag("a", "graphic"))
    graphic_data = ET.SubElement(graphic, tag("a", "graphicData"), {"uri": NS["pic"]})
    picture = ET.SubElement(graphic_data, tag("pic", "pic"))
    nv = ET.SubElement(picture, tag("pic", "nvPicPr"))
    ET.SubElement(nv, tag("pic", "cNvPr"), {"id": "0", "name": path.name, "descr": caption})
    ET.SubElement(nv, tag("pic", "cNvPicPr"))
    fill = ET.SubElement(picture, tag("pic", "blipFill"))
    ET.SubElement(fill, tag("a", "blip"), {tag("r", "embed"): rel_id})
    stretch = ET.SubElement(fill, tag("a", "stretch"))
    ET.SubElement(stretch, tag("a", "fillRect"))
    shape = ET.SubElement(picture, tag("pic", "spPr"))
    ET.SubElement(shape, tag("a", "xfrm"))
    geometry = ET.SubElement(shape, tag("a", "prstGeom"), {"prst": "rect"})
    ET.SubElement(geometry, tag("a", "avLst"))


def docx() -> None:
    document = ET.Element(tag("w", "document"))
    body = ET.SubElement(document, tag("w", "body"))
    items = parse_report()
    figure_path: Path | None = None
    for kind, value in items:
        if kind == "image":
            figure_path = (ROOT / value).resolve()
            if not figure_path.is_file() or ROOT.resolve() not in figure_path.parents:
                raise FileNotFoundError(f"Report image is missing or outside the project: {value}")
            word_picture(body, "rIdImage", figure_path, "Figure 1. Actual application comparison of the source and all eight computed transformations.")
        elif kind == "title":
            word_paragraph(body, value, "Title")
        elif kind == "heading":
            word_paragraph(body, value, "Heading1")
        elif kind == "subheading":
            word_paragraph(body, value, "Heading2")
        else:
            word_paragraph(body, value, "Normal", bullet=kind == "bullet")
    section = ET.SubElement(body, tag("w", "sectPr"))
    ET.SubElement(section, tag("w", "pgSz"), {tag("w", "w"): "12240", tag("w", "h"): "15840"})
    ET.SubElement(section, tag("w", "pgMar"), {tag("w", "top"): "900", tag("w", "right"): "1000", tag("w", "bottom"): "900", tag("w", "left"): "1000"})

    styles = ET.Element(tag("w", "styles"))
    defaults = ET.SubElement(styles, tag("w", "docDefaults"))
    run_default = ET.SubElement(defaults, tag("w", "rPrDefault"))
    run_props = ET.SubElement(run_default, tag("w", "rPr"))
    ET.SubElement(run_props, tag("w", "rFonts"), {tag("w", "ascii"): "Aptos", tag("w", "hAnsi"): "Aptos"})
    ET.SubElement(run_props, tag("w", "sz"), {tag("w", "val"): "22"})
    style_specs = [("Normal", "Normal", "22", False), ("Title", "Title", "34", True), ("Heading1", "heading 1", "28", True), ("Heading2", "heading 2", "24", True), ("Caption", "Caption", "18", False)]
    for style_id, name, size, bold in style_specs:
        style = ET.SubElement(styles, tag("w", "style"), {tag("w", "type"): "paragraph", tag("w", "styleId"): style_id})
        ET.SubElement(style, tag("w", "name"), {tag("w", "val"): name})
        props = ET.SubElement(style, tag("w", "rPr"))
        ET.SubElement(props, tag("w", "sz"), {tag("w", "val"): size})
        if bold:
            ET.SubElement(props, tag("w", "b"))

    with zipfile.ZipFile(ROOT / "report.docx", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '''<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>''')
        archive.writestr("_rels/.rels", '''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>''')
        archive.writestr("word/document.xml", xml_bytes(document))
        archive.writestr("word/styles.xml", xml_bytes(styles))
        archive.writestr("word/_rels/document.xml.rels", '''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rIdImage" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/comparison.png"/></Relationships>''')
        if figure_path:
            archive.write(figure_path, "word/media/comparison.png")


def parse_slides() -> list[dict[str, object]]:
    slides: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    for line in (ROOT / "presentation.md").read_text(encoding="utf-8").splitlines():
        heading = re.match(r"## Slide \d+ — (.+?) \((.+?)\)", line)
        if heading:
            current = {"title": f"{heading.group(1)}  •  {heading.group(2)}", "body": [], "image": None}
            slides.append(current)
            continue
        if current is None:
            continue
        visual = re.match(r"Visual:\s*`([^`]+)`", line)
        if visual:
            image = (ROOT / visual.group(1)).resolve()
            if not image.is_file() or ROOT.resolve() not in image.parents:
                raise FileNotFoundError(f"Presentation image is missing or outside the project: {visual.group(1)}")
            current["image"] = image
        elif line.startswith("- "):
            current["body"].append(clean_inline(line[2:]))
        elif line.startswith("`"):
            current["body"].append(clean_inline(line))
    return slides


def ppt_shape(parent: ET.Element, shape_id: int, name: str, text: str, x: int, y: int, cx: int, cy: int, *, title: bool = False) -> None:
    shape = ET.SubElement(parent, tag("p", "sp"))
    nv = ET.SubElement(shape, tag("p", "nvSpPr"))
    ET.SubElement(nv, tag("p", "cNvPr"), {"id": str(shape_id), "name": name})
    ET.SubElement(nv, tag("p", "cNvSpPr"), {"txBox": "1"})
    ET.SubElement(nv, tag("p", "nvPr"))
    sppr = ET.SubElement(shape, tag("p", "spPr"))
    xfrm = ET.SubElement(sppr, tag("a", "xfrm"))
    ET.SubElement(xfrm, tag("a", "off"), {"x": str(x), "y": str(y)})
    ET.SubElement(xfrm, tag("a", "ext"), {"cx": str(cx), "cy": str(cy)})
    geom = ET.SubElement(sppr, tag("a", "prstGeom"), {"prst": "rect"})
    ET.SubElement(geom, tag("a", "avLst"))
    ET.SubElement(sppr, tag("a", "noFill"))
    txbody = ET.SubElement(shape, tag("p", "txBody"))
    ET.SubElement(txbody, tag("a", "bodyPr"), {"wrap": "square", "lIns": "0", "rIns": "0", "tIns": "0", "bIns": "0"})
    ET.SubElement(txbody, tag("a", "lstStyle"))
    for index, line in enumerate(text.split("\n")):
        para = ET.SubElement(txbody, tag("a", "p"))
        ppr = ET.SubElement(para, tag("a", "pPr"))
        if not title and index > 0:
            ppr.set("marL", "260000")
            ppr.set("indent", "-180000")
            bullet = ET.SubElement(ppr, tag("a", "buChar"))
            bullet.set("char", "•")
        run = ET.SubElement(para, tag("a", "r"))
        props = ET.SubElement(run, tag("a", "rPr"), {"lang": "en-US", "sz": "3000" if title else "1900", "b": "1" if title else "0"})
        ET.SubElement(props, tag("a", "solidFill")).append(ET.Element(tag("a", "srgbClr"), {"val": "17324D" if title else "253746"}))
        ET.SubElement(run, tag("a", "t")).text = line
        ET.SubElement(para, tag("a", "endParaRPr"), {"lang": "en-US"})


def add_picture(parent: ET.Element, shape_id: int, rel_id: str, path: Path, x: int, y: int, max_cx: int, max_cy: int) -> None:
    width, height = image_dimensions(path)
    scale = min(max_cx / width, max_cy / height)
    cx, cy = round(width * scale), round(height * scale)
    pic = ET.SubElement(parent, tag("p", "pic"))
    nv = ET.SubElement(pic, tag("p", "nvPicPr"))
    ET.SubElement(nv, tag("p", "cNvPr"), {"id": str(shape_id), "name": path.name})
    ET.SubElement(nv, tag("p", "cNvPicPr"))
    ET.SubElement(nv, tag("p", "nvPr"))
    fill = ET.SubElement(pic, tag("p", "blipFill"))
    ET.SubElement(fill, tag("a", "blip"), {tag("r", "embed"): rel_id})
    stretch = ET.SubElement(fill, tag("a", "stretch"))
    ET.SubElement(stretch, tag("a", "fillRect"))
    sppr = ET.SubElement(pic, tag("p", "spPr"))
    xfrm = ET.SubElement(sppr, tag("a", "xfrm"))
    ET.SubElement(xfrm, tag("a", "off"), {"x": str(x), "y": str(y)})
    ET.SubElement(xfrm, tag("a", "ext"), {"cx": str(cx), "cy": str(cy)})
    geom = ET.SubElement(sppr, tag("a", "prstGeom"), {"prst": "rect"})
    ET.SubElement(geom, tag("a", "avLst"))


def group_tree(parent: ET.Element) -> ET.Element:
    tree = ET.SubElement(parent, tag("p", "spTree"))
    nv = ET.SubElement(tree, tag("p", "nvGrpSpPr"))
    ET.SubElement(nv, tag("p", "cNvPr"), {"id": "1", "name": ""})
    ET.SubElement(nv, tag("p", "cNvGrpSpPr"))
    ET.SubElement(nv, tag("p", "nvPr"))
    group_props = ET.SubElement(tree, tag("p", "grpSpPr"))
    transform = ET.SubElement(group_props, tag("a", "xfrm"))
    ET.SubElement(transform, tag("a", "off"), {"x": "0", "y": "0"})
    ET.SubElement(transform, tag("a", "ext"), {"cx": "0", "cy": "0"})
    ET.SubElement(transform, tag("a", "chOff"), {"x": "0", "y": "0"})
    ET.SubElement(transform, tag("a", "chExt"), {"cx": "0", "cy": "0"})
    return tree


def relation(parent: ET.Element, rel_id: str, rel_type: str, target: str) -> None:
    ET.SubElement(parent, tag("rel", "Relationship"), {"Id": rel_id, "Type": f"{NS['r']}/{rel_type}", "Target": target})


def make_pptx() -> None:
    slides = parse_slides()
    pres = ET.Element(tag("p", "presentation"))
    master_ids = ET.SubElement(pres, tag("p", "sldMasterIdLst"))
    ET.SubElement(master_ids, tag("p", "sldMasterId"), {"id": "2147483648", tag("r", "id"): "rId1"})
    slide_ids = ET.SubElement(pres, tag("p", "sldIdLst"))
    for index in range(1, len(slides) + 1):
        ET.SubElement(slide_ids, tag("p", "sldId"), {"id": str(255 + index), tag("r", "id"): f"rId{index + 1}"})
    ET.SubElement(pres, tag("p", "sldSz"), {"cx": "12192000", "cy": "6858000", "type": "wide"})
    ET.SubElement(pres, tag("p", "notesSz"), {"cx": "6858000", "cy": "9144000"})
    ET.SubElement(pres, tag("p", "defaultTextStyle"))

    master = ET.Element(tag("p", "sldMaster"))
    master_cs = ET.SubElement(master, tag("p", "cSld"))
    group_tree(master_cs)
    ET.SubElement(master, tag("p", "clrMap"), {
        "bg1": "lt1", "tx1": "dk1", "bg2": "lt2", "tx2": "dk2",
        "accent1": "accent1", "accent2": "accent2", "accent3": "accent3",
        "accent4": "accent4", "accent5": "accent5", "accent6": "accent6",
        "hlink": "hlink", "folHlink": "folHlink",
    })
    layout_ids = ET.SubElement(master, tag("p", "sldLayoutIdLst"))
    ET.SubElement(layout_ids, tag("p", "sldLayoutId"), {"id": "1", tag("r", "id"): "rId1"})
    text_styles = ET.SubElement(master, tag("p", "txStyles"))
    ET.SubElement(text_styles, tag("p", "titleStyle"))
    ET.SubElement(text_styles, tag("p", "bodyStyle"))
    ET.SubElement(text_styles, tag("p", "otherStyle"))

    layout = ET.Element(tag("p", "sldLayout"), {"type": "blank", "preserve": "1"})
    layout_cs = ET.SubElement(layout, tag("p", "cSld"), {"name": "Blank"})
    group_tree(layout_cs)
    layout_color = ET.SubElement(layout, tag("p", "clrMapOvr"))
    ET.SubElement(layout_color, tag("a", "masterClrMapping"))

    theme = ET.fromstring('''<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Linear Algebra"><a:themeElements><a:clrScheme name="Linear Algebra"><a:dk1><a:srgbClr val="17324D"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="253746"/></a:dk2><a:lt2><a:srgbClr val="F3F6F8"/></a:lt2><a:accent1><a:srgbClr val="2878B5"/></a:accent1><a:accent2><a:srgbClr val="E3A52F"/></a:accent2><a:accent3><a:srgbClr val="2B9A73"/></a:accent3><a:accent4><a:srgbClr val="8D67A8"/></a:accent4><a:accent5><a:srgbClr val="D3655A"/></a:accent5><a:accent6><a:srgbClr val="55A6B8"/></a:accent6><a:hlink><a:srgbClr val="2878B5"/></a:hlink><a:folHlink><a:srgbClr val="8D67A8"/></a:folHlink></a:clrScheme><a:fontScheme name="Aptos"><a:majorFont><a:latin typeface="Aptos Display"/></a:majorFont><a:minorFont><a:latin typeface="Aptos"/></a:minorFont></a:fontScheme><a:fmtScheme name="Simple"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>''')

    slide_roots: list[ET.Element] = []
    media: list[tuple[str, Path]] = []
    slide_rels: list[ET.Element] = []
    for index, data in enumerate(slides, start=1):
        slide = ET.Element(tag("p", "sld"))
        cs = ET.SubElement(slide, tag("p", "cSld"))
        tree = group_tree(cs)
        ppt_shape(tree, 2, "Title", str(data["title"]), 640000, 220000, 10800000, 750000, title=True)
        body = list(data["body"])
        ppt_shape(tree, 3, "Content", "\n".join(body), 720000, 1250000, 4950000 if data["image"] else 10800000, 5000000)
        slide_rel = ET.Element(tag("rel", "Relationships"))
        relation(slide_rel, "rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")
        if data["image"]:
            image_path = data["image"]
            media_name = f"image{index}.png"
            rel_id = "rId2"
            add_picture(tree, 4, rel_id, image_path, 6_050_000, 1_450_000, 6_200_000, 4_850_000)
            relation(slide_rel, rel_id, "image", f"../media/{media_name}")
            media.append((media_name, image_path))
        clr = ET.SubElement(slide, tag("p", "clrMapOvr"))
        ET.SubElement(clr, tag("a", "masterClrMapping"))
        slide_roots.append(slide)
        slide_rels.append(slide_rel)

    presentation_rels = ET.Element(tag("rel", "Relationships"))
    relation(presentation_rels, "rId1", "slideMaster", "slideMasters/slideMaster1.xml")
    for index in range(1, len(slides) + 1):
        relation(presentation_rels, f"rId{index + 1}", "slide", f"slides/slide{index}.xml")
    master_rels = ET.Element(tag("rel", "Relationships"))
    relation(master_rels, "rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")
    relation(master_rels, "rId2", "theme", "../theme/theme1.xml")
    layout_rels = ET.Element(tag("rel", "Relationships"))
    relation(layout_rels, "rId1", "slideMaster", "../slideMasters/slideMaster1.xml")
    root_rels = ET.Element(tag("rel", "Relationships"))
    relation(root_rels, "rId1", "officeDocument", "ppt/presentation.xml")

    content_types = ['''<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>''', '''<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>''']
    content_types.extend(f'<Override PartName="/ppt/slides/slide{index}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for index in range(1, len(slides) + 1))
    ct_xml = '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + ''.join(content_types) + '</Types>'

    with zipfile.ZipFile(ROOT / "presentation.pptx", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", ct_xml)
        archive.writestr("_rels/.rels", xml_bytes(root_rels))
        archive.writestr("ppt/presentation.xml", xml_bytes(pres))
        archive.writestr("ppt/_rels/presentation.xml.rels", xml_bytes(presentation_rels))
        archive.writestr("ppt/slideMasters/slideMaster1.xml", xml_bytes(master))
        archive.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", xml_bytes(master_rels))
        archive.writestr("ppt/slideLayouts/slideLayout1.xml", xml_bytes(layout))
        archive.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", xml_bytes(layout_rels))
        archive.writestr("ppt/theme/theme1.xml", xml_bytes(theme))
        for index, (slide, rels) in enumerate(zip(slide_roots, slide_rels), start=1):
            archive.writestr(f"ppt/slides/slide{index}.xml", xml_bytes(slide))
            archive.writestr(f"ppt/slides/_rels/slide{index}.xml.rels", xml_bytes(rels))
        for name, path in media:
            archive.write(path, f"ppt/media/{name}")


if __name__ == "__main__":
    docx()
    make_pptx()
    print("Created report.docx and presentation.pptx with the actual generated comparison images.")
