from typing import Literal, TypeAlias, get_args

GenerationRepresentation = Literal["latent", "pixel"]
LatentGenerationInputEmbedder = Literal["linear"]
PixelGenerationInputEmbedder = Literal["bottleneck", "conv_patch"]
GenerationInputEmbedder: TypeAlias = (
    LatentGenerationInputEmbedder | PixelGenerationInputEmbedder
)
GenerationOutputHead = Literal["linear", "mlp", "conv"]

GENERATION_REPRESENTATIONS: tuple[GenerationRepresentation, ...] = get_args(
    GenerationRepresentation
)
GENERATION_INPUT_EMBEDDERS: tuple[GenerationInputEmbedder, ...] = (
    *get_args(LatentGenerationInputEmbedder),
    *get_args(PixelGenerationInputEmbedder),
)
GENERATION_OUTPUT_HEADS: tuple[GenerationOutputHead, ...] = get_args(
    GenerationOutputHead
)
