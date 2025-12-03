from paper2layout.utils.schema import HTMLLayout, SciPostGen

from .serialization import (
    BaseSerializer,
    CompletionSerializer,
    CompletionTextTypeSerializer,
    TextType2LayoutSerializer,
    UnconditionalSerializer,
)


class PromptBuilder:
    def __init__(self, task: str):
        self.task = task
        self.serializer_map = {
            "unconditional": UnconditionalSerializer,
            "gen_text_type": TextType2LayoutSerializer,
            "completion": CompletionSerializer,
            "completion_text_type": CompletionTextTypeSerializer,
        }
        serializer_cls: BaseSerializer = self.serializer_map[task]
        self.serializer = serializer_cls()

    @staticmethod
    def _sort_layout_blocks_by_top(layout: HTMLLayout) -> HTMLLayout:
        """Sort layout blocks by their top position."""
        sorted_blocks = sorted(layout.layoutBlocks, key=lambda b: (b.layoutStyle.bbox.top))
        return HTMLLayout(
            layoutBlocks=sorted_blocks,
            canvasWidth=layout.canvasWidth,
            canvasHeight=layout.canvasHeight,
        )

    def _rescale_train_examples(
        self,
        train_example: SciPostGen,
        test_canvas_width: int,
        test_canvas_height: int,
    ) -> HTMLLayout:
        """Rescale train example canvas size to test example canvas size."""
        sorted_layout = self._sort_layout_blocks_by_top(train_example.poster.layout)
        for block in sorted_layout.layoutBlocks:
            block.layoutStyle.bbox = block.layoutStyle.bbox.rescale(
                test_canvas_width / train_example.poster.layout.canvasWidth,
                test_canvas_height / train_example.poster.layout.canvasHeight
            )
        layout = HTMLLayout(
            layoutBlocks=sorted_layout.layoutBlocks,
            canvasWidth=test_canvas_width,
            canvasHeight=test_canvas_height,
        )
        return layout

    def build_prompt(self, train_examples: list[SciPostGen], test_example: SciPostGen, separator_between_samples="\n\n") -> str:
        # rescale train example canvas size to test example canvas size
        test_canvas_width = test_example.poster.layout.canvasWidth
        test_canvas_height = test_example.poster.layout.canvasHeight
        example_layouts = [
            self._rescale_train_examples(
                train_example=train_example,
                test_canvas_width=test_canvas_width,
                test_canvas_height=test_canvas_height
            )
            for train_example in train_examples
        ]

        prompt = []
        prompt.append(self.serializer.task_type)
        for idx, (example_layout, train_example) in enumerate(zip(example_layouts, train_examples)):
            sorted_example_layout = self._sort_layout_blocks_by_top(example_layout)
            prompt.append(f"Here is example {idx + 1}.")
            if self.task in ["unconditional", "completion"]:
                prompt.append(self.serializer.build_input(sorted_example_layout))
            elif self.task == "gen_text_type" or self.task == "completion_text_type":
                prompt.append(self.serializer.build_input(layout=sorted_example_layout, text_info=train_example.paper.textInfo, text_layout=train_example.paper.layout))
            else:
                raise ValueError(f"Unknown task type: {self.task}")

            prompt.append(self.serializer.build_output(sorted_example_layout))

        prompt.append("Please generate a layout.")
        sorted_test_layout = self._sort_layout_blocks_by_top(test_example.poster.layout)
        if self.task in ["unconditional", "completion"]:
            prompt.append(self.serializer.build_input(layout=sorted_test_layout))
        elif self.task == "gen_text_type" or self.task == "completion_text_type":
            prompt.append(self.serializer.build_input(layout=sorted_test_layout, text_info=test_example.paper.textInfo, text_layout=test_example.paper.layout))
        else:
            raise ValueError(f"Unknown task type: {self.task}")
        prompt.append("Output: ")
        return separator_between_samples.join(prompt)
