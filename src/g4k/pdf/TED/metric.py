"""Tree Edit Distance based Similarity (TEDS) metric for HTML tables."""

# Copyright 2020 IBM
# Author: peter.zhong@au1.ibm.com
#
# This is free software; you can redistribute it and/or modify
# it under the terms of the Apache 2.0 License.
#
# This software is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# Apache 2.0 License for more details.
from collections import deque
from typing import Any, Dict, List, Optional

import distance
from apted import APTED, Config
from apted.helpers import Tree
from lxml import etree, html
from tqdm import tqdm

from .parallel import parallel_process  # noqa: TID252


class TableTree(Tree):
    """Table Tree."""

    def __init__(
        self,
        tag: str,
        colspan: Optional[int] = None,
        rowspan: Optional[int] = None,
        content: Optional[List[str]] = None,
        *children: Tree,
    ):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.content = content
        self.children = list(children)

    def bracket(self) -> str:
        """Show tree using brackets notation."""
        if self.tag == "td":
            result = '"tag": %s, "colspan": %d, "rowspan": %d, "text": %s' % (  # type: ignore
                self.tag,
                self.colspan,
                self.rowspan,
                self.content,
            )
        else:
            result = '"tag": %s' % self.tag
        for child in self.children:
            result += child.bracket()
        return "{{{}}}".format(result)


class CustomConfig(Config):
    """Custom Configuration for APTED."""

    @staticmethod
    def maximum(*sequences: List[str]) -> int:
        """Get maximum possible value."""
        return max(map(len, sequences))

    def normalized_distance(self, *sequences: List[str] | None) -> Any:
        """Get distance from 0 to 1."""
        return float(distance.levenshtein(*sequences)) / self.maximum(*sequences)  # type: ignore

    def rename(self, node1: TableTree, node2: TableTree) -> Any:
        """Compares attributes of trees."""
        if (
            (node1.tag != node2.tag)
            or (node1.colspan != node2.colspan)
            or (node1.rowspan != node2.rowspan)
        ):
            return 1.0
        if node1.tag == "td" and (node1.content or node2.content):
            return self.normalized_distance(node1.content, node2.content)
        return 0.0


class TEDS(object):
    """Tree Edit Distance based Similarity."""

    def __init__(
        self,
        structure_only: bool = False,
        n_jobs: int = 1,
        ignore_nodes: Optional[List[str]] = None,
    ):
        assert isinstance(n_jobs, int) and (n_jobs >= 1), "n_jobs must be an integer greater than 1"
        self.structure_only = structure_only
        self.n_jobs = n_jobs
        self.ignore_nodes = ignore_nodes
        self.__tokens__: List[str] = []

    def tokenize(self, node: etree._Element) -> None:
        """Tokenizes table cells."""
        self.__tokens__.append("<%s>" % node.tag)
        if node.text is not None:
            self.__tokens__ += list(node.text)
        for n in node.getchildren():
            self.tokenize(n)
        if node.tag != "unk":
            self.__tokens__.append("</%s>" % node.tag)
        if node.tag != "td" and node.tail is not None:
            self.__tokens__ += list(node.tail)

    def load_html_tree(self, node: etree._Element, parent: Optional[TableTree] = None) -> Any:
        """Converts an HTML tree to the format required by apted.

        Args:
            node (etree._Element): The current HTML node to process.
            parent (Optional[TableTree]): The parent TableTree node. Defaults to None.

        Returns:
            TableTree: The root of the converted TableTree structure.

        """
        """Converts HTML tree to the format required by apted."""
        if node.tag == "td":
            if self.structure_only:
                cell = []
            else:
                self.__tokens__ = []
                self.tokenize(node)
                cell = self.__tokens__[1:-1].copy()
            new_node = TableTree(
                node.tag,
                int(node.attrib.get("colspan", "1")),
                int(node.attrib.get("rowspan", "1")),
                cell,
                *deque(),
            )
        else:
            new_node = TableTree(node.tag, None, None, None, *deque())
        if parent is not None:
            parent.children.append(new_node)
        if node.tag != "td":
            for n in node.getchildren():
                self.load_html_tree(n, new_node)
        if parent is None:
            return new_node

    def evaluate(self, pred: str, true: str) -> float:
        """Computes TEDS score between the prediction and the ground truth of a given sample."""
        if (not pred) or (not true):
            return 0.0
        parser = html.HTMLParser(remove_comments=True, encoding="utf-8")
        pred_obj: Any = html.fromstring(pred, parser=parser)
        true_obj: Any = html.fromstring(true, parser=parser)
        if pred_obj.xpath("//table") and true_obj.xpath("//table"):
            pred_obj = pred_obj.xpath("//table")[0]
            true_obj = true_obj.xpath("//table")[0]
            if self.ignore_nodes:
                etree.strip_tags(pred_obj, *self.ignore_nodes)
                etree.strip_tags(true_obj, *self.ignore_nodes)
            n_nodes_pred = len(pred_obj.xpath(".//*"))
            n_nodes_true = len(true_obj.xpath(".//*"))
            n_nodes = max(n_nodes_pred, n_nodes_true)
            tree_pred = self.load_html_tree(pred_obj)
            tree_true = self.load_html_tree(true_obj)
            distance = APTED(tree_pred, tree_true, CustomConfig()).compute_edit_distance()
            return 1.0 - (float(distance) / n_nodes)
        else:
            return 0.0

    def batch_evaluate(
        self, pred_json: Dict[str, str], true_json: Dict[str, Dict[str, str]]
    ) -> list[float]:
        """Computes TEDS score between the prediction and the ground truth of a batch of samples.

        @params pred_json: {'FILENAME': 'HTML CODE', ...}
        @params true_json: {'FILENAME': {'html': 'HTML CODE'}, ...}
        @output: {'FILENAME': 'TEDS SCORE', ...}.
        """
        samples = true_json.keys()
        if self.n_jobs == 1:
            scores = [
                self.evaluate(pred_json.get(filename, ""), true_json[filename]["html"])
                for filename in tqdm(samples)
            ]
        else:
            inputs = [
                {"pred": pred_json.get(filename, ""), "true": true_json[filename]["html"]}
                for filename in samples
            ]
            scores = parallel_process(
                inputs, self.evaluate, use_kwargs=True, n_jobs=self.n_jobs, front_num=1
            )
        scores = dict(zip(samples, scores))  # type: ignore
        return scores
