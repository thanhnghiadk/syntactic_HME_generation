################################################################
# inkml.py - InkML parsing lib
#
# Original Author: H. Mouchere, Feb. 2014
# Updated Author: Sivic, Feb. 2020
# Copyright (c) 2014, Harold Mouchere
################################################################

import xml.etree.ElementTree as ET

from transformation import transformation
import numpy as np


def trace_order(trace_id):
    """Sort numeric trace identifiers by value and named identifiers by text."""
    return (0, int(trace_id), trace_id) if trace_id.isdecimal() else (1, 0, trace_id)

class Segment(object):
    """Class to reprsent a Segment compound of strokes (id) with an id and label."""
    __slots__ = ('id', 'label', 'strId')

    def __init__(self, *args):
        if len(args) == 3:
            self.id = args[0]
            self.label = args[1]
            self.strId = args[2]
        else:
            self.id = "none"
            self.label = ""
            self.strId = set([])


class Inkml(object):
    """Class to represent an INKML file with strokes, segmentation and labels"""
    __slots__ = ('fileName', 'strokes', 'strkOrder', 'segments', 'truth', 'UI', "strokes_num", "x_mean", "y_mean", "x_min", "y_max", "width", "height");

    NS = {'ns': 'http://www.w3.org/2003/InkML', 'xml': 'http://www.w3.org/XML/1998/namespace'}

    ##################################
    # Constructors (in __init__)
    ##################################
    def __init__(self, *args):
        """can be read from an inkml file (first arg)"""
        self.fileName = None
        self.strokes = {}
        self.strkOrder = []
        self.strokes_num = {}
        self.x_mean = 0
        self.y_mean = 0
        self.x_min = 0
        self.y_max = 0
        self.width = 0
        self.height = 0
        self.segments = {}
        self.truth = ""
        self.UI = ""
        if len(args) == 1:
            self.fileName = args[0]
            self.loadFromFile()

    def fixNS(self, ns, att):
        """Build the right tag or element name with namespace"""
        return '{' + Inkml.NS[ns] + '}' + att

    def loadFromFile(self):
        """load the ink from an inkml file (strokes, segments, labels)"""
        tree = ET.parse(self.fileName)
        # # ET.register_namespace();
        root = tree.getroot()
        for info in root.findall('ns:annotation', namespaces=Inkml.NS):
            if 'type' in info.attrib:
                if info.attrib['type'] == 'truth':
                    self.truth = (info.text or '').strip()
                if info.attrib['type'] == 'UI':
                    self.UI = (info.text or '').strip()
        for strk in root.findall('ns:trace', namespaces=Inkml.NS):
            self.strokes[strk.attrib['id']] = strk.text.strip()
            self.strkOrder.append(strk.attrib['id'])
        segments = root.find('ns:traceGroup', namespaces=Inkml.NS)
        if segments is None or len(segments) == 0:
            return
        for seg in (segments.iterfind('ns:traceGroup', namespaces=Inkml.NS)):
            id = seg.attrib[self.fixNS('xml', 'id')]
            label = seg.find('ns:annotation', namespaces=Inkml.NS).text
            strkList = set([])
            for t in seg.findall('ns:traceView', namespaces=Inkml.NS):
                strkList.add(t.attrib['traceDataRef'])
            self.segments[id] = Segment(id, label, strkList)

    def getInkML(self, file):
        """Write strokes, segmentation, and ground truth as UTF-8 InkML."""
        self._write(file, withseg=True, with_truth=True)

    def isRightSeg(self, seg):
        """return true is the set seg is an existing segmentation"""
        for s in self.segments.values():
            if s.strId == seg:
                return True
        return False

    def getInkMLwithoutGT(self, withseg, file):
        """Write strokes and optional segmentation without expression truth."""
        self._write(file, withseg=withseg, with_truth=False)

    def _write(self, file, *, withseg, with_truth):
        ink = ET.Element('ink', xmlns=self.NS['ns'])
        trace_format = ET.SubElement(ink, 'traceFormat')
        for axis in ('X', 'Y'):
            ET.SubElement(trace_format, 'channel', name=axis, type='decimal')
        if with_truth:
            ET.SubElement(ink, 'annotation', type='truth').text = self.truth
        ET.SubElement(ink, 'annotation', type='UI').text = self.UI
        for trace_id in sorted(self.strokes, key=trace_order):
            ET.SubElement(ink, 'trace', id=trace_id).text = self.strokes[trace_id]
        if withseg:
            container = ET.SubElement(ink, 'traceGroup')
            for segment_id, segment in self.segments.items():
                group = ET.SubElement(container, 'traceGroup', {'xml:id': segment_id})
                ET.SubElement(group, 'annotation', type='truth').text = segment.label
                for trace_id in sorted(segment.strId, key=trace_order):
                    ET.SubElement(group, 'traceView', traceDataRef=trace_id)
        ET.indent(ink, space='  ')
        ET.ElementTree(ink).write(file, encoding='utf-8', xml_declaration=True)

    def select(self, ids):
        """Copy the specified strokes and their surviving segment references."""
        selection = Inkml()
        selection.fileName = self.fileName
        selection.truth = self.truth
        selection.UI = self.UI
        selection.strokes = self.strokes
        selection.segments = self.segments
        selection.filter_strokes(ids, self.truth)
        return selection

    def filter_strokes(self, ids, new_truth):
        ids = set(ids)
        self.truth = new_truth
        self.strokes = {trace_id: data for trace_id, data in self.strokes.items() if trace_id in ids}
        self.strkOrder = list(self.strokes)
        self.segments = {
            segment_id: Segment(segment_id, segment.label, retained)
            for segment_id, segment in self.segments.items()
            if (retained := segment.strId & self.strokes.keys())
        }

    @staticmethod
    def _read_points(stroke):
        x_points, y_points = [], []
        # Keep the original coordinate convention and decimal normalization.
        decimal = '.' in stroke
        for point in stroke.split(','):
            y, x, *_ = point.split()
            x_points.append(int(float(x) * 100000) if decimal else int(x))
            y_points.append(int(float(y) * 100000) if decimal else int(y))
        return x_points, y_points

    def parse_stroke_data(self, selected_ids):
        ids = set(selected_ids)
        if not ids:
            raise ValueError('At least one trace is required to compute a bounding box')
        missing = ids - self.strokes.keys()
        if missing:
            raise ValueError(f'InkML is missing trace IDs: {", ".join(sorted(missing))}')

        self.strokes_num = {}
        all_x, all_y = [], []
        for trace_id in self.strokes:
            if trace_id in ids:
                x_points, y_points = self._read_points(self.strokes[trace_id])
                self.strokes_num[trace_id] = {'x_points': x_points, 'y_points': y_points}
                all_x.extend(x_points)
                all_y.extend(y_points)

        self.x_mean = np.mean(all_x)
        self.y_mean = np.mean(all_y)
        self.x_min = min(all_x)
        self.y_max = max(all_y)
        self.width = max(all_x) - self.x_min
        self.height = self.y_max - min(all_y)

    # stroke data number to string
    def update_stroke_data(self, selected_ids):
        for _id in self.strokes.keys():
            if _id in selected_ids:
                _new_stroke_data = []

                for _xx, _yy in zip(self.strokes_num[_id]["x_points"], self.strokes_num[_id]["y_points"]):
                    _new_stroke_data.append("%d %d" % (int(_yy), int(_xx)))

                self.strokes[_id] = ", ".join(_new_stroke_data)

    def re_arrange_stroke_value(self, selected_ids, padd):

        # strokke data string to number
        self.parse_stroke_data(selected_ids)

        min_x = self.x_min
        min_y = self.y_max - self.height

        # transformation
        _new_stroke_num = {}
        for _id in self.strokes.keys():
            if _id in selected_ids:
                # transformation
                _x_points, _y_points = transformation(x_points=self.strokes_num[_id]["x_points"],
                                                      y_points=self.strokes_num[_id]["y_points"],
                                                      angle_factor=0,
                                                      scale_factor=1,
                                                      translate_x_factor=padd - min_x,
                                                      translate_y_factor=padd - min_y,
                                                      center_x=self.x_mean,
                                                      center_y=self.y_mean)

                # save
                _new_stroke_num[_id] = {
                    "x_points": _x_points,
                    "y_points": _y_points
                }
        self.strokes_num = _new_stroke_num

        # update stroke string
        self.update_stroke_data(selected_ids)

    def transformation(self, selected_ids, angle_factor=0, scale_factor=1, tx_factor=0, ty_factor=0):
        # strokke data string to number
        self.parse_stroke_data(selected_ids)

        if self.height == 0 or self.width == 0:
            angle_factor = 0
        else:
            ratio = self.width / self.height
            if ratio < 1:
                ratio = 1/ratio
            angle_factor = angle_factor / ratio

        # transformation
        _new_stroke_num = {}
        for _id in self.strokes.keys():
            if _id in selected_ids:
                # transformation
                _x_points, _y_points = transformation(x_points=self.strokes_num[_id]["x_points"],
                                                      y_points=self.strokes_num[_id]["y_points"],
                                                      angle_factor=angle_factor,
                                                      translate_x_factor=tx_factor,
                                                      translate_y_factor=ty_factor,
                                                      scale_factor=scale_factor,
                                                      center_x=self.x_mean,
                                                      center_y=self.y_mean)

                # save
                _new_stroke_num[_id] = {
                    "x_points": _x_points,
                    "y_points": _y_points
                }

        self.strokes_num = _new_stroke_num

        # update stroke string
        self.update_stroke_data(selected_ids)

    def get_bound_box(self, selected_ids):
        # strokke data string to number
        self.parse_stroke_data(selected_ids)

        return self.x_min, self.y_max - self.height, self.width, self.height

    def get_sid_segid(self):
        max_trace = max((int(key) for key in self.strokes if key.isdecimal()), default=0)
        max_segment = max((int(key) for key in self.segments if key.isdecimal()), default=0)
        return max_trace, max_segment

    def update_sid_segid(self, max_sid, max_segid):
        """Renumber traces and segments together without overwriting donor IDs."""
        id_map = {
            trace_id: str(index)
            for index, trace_id in enumerate(sorted(self.strokes, key=trace_order), max_sid + 1)
        }
        segments = {}
        for index, segment in enumerate(self.segments.values(), max_segid + 1):
            references = segment.strId & id_map.keys()
            if references:
                segment_id = str(index)
                segments[segment_id] = Segment(
                    segment_id, segment.label, {id_map[reference] for reference in references}
                )
        self.strokes = {new_id: self.strokes[old_id] for old_id, new_id in id_map.items()}
        self.strkOrder = list(self.strokes)
        self.segments = segments
        return id_map

    def swap_ink_object(self, ori_ids, new_ink_objs, new_gt):
        self.filter_strokes(self.strokes.keys() - set(ori_ids), new_gt)
        self.strokes.update(new_ink_objs.strokes)
        self.segments.update(new_ink_objs.segments)
        self.strkOrder = list(self.strokes)

    def get_stroke_data(self, selected_ids):
        all_x, all_y = [], []
        for trace_id, data in self.strokes.items():
            if trace_id in selected_ids:
                x_points, y_points = self._read_points(data)
                all_x.extend(x_points)
                all_y.extend(y_points)
                all_x.append(-1)
                all_y.append(-1)
        return all_x, all_y
