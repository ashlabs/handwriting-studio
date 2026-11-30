
"""Conditional encoder-decoder Transformer for handwriting generation.

The encoder constructs contextual representations of input text.
The autoregressive decoder combines preceding trajectory information
with encoded text through causal self-attention and cross-attention.

Probabilistic trajectory prediction is handled by a separate
output head.
"""

import math

import torch
from torch import nn

from handwriting_studio.model_configuration import (
    HandwritingModelConfiguration,
)
from handwriting_studio.positional_encoding import (
    SinusoidalPositionalEncoding,
)


def create_causal_attention_mask(
    sequence_length: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Construct a Boolean causal self-attention mask.

    Args:
        sequence_length: Number of decoder input positions.
        device: Device on which the mask is constructed.

    Returns:
        Boolean tensor of shape
        (sequence_length, sequence_length).

        True identifies blocked future positions.
        False identifies accessible positions.
    """
    if (
        type(sequence_length) is not int
        or sequence_length <= 0
    ):
        raise ValueError(
            "Sequence length must be a positive integer"
        )

    return torch.triu(
        torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=device,
        ),
        diagonal=1,
    )


class HandwritingTransformer(nn.Module):
    """Conditional autoregressive Transformer backbone.

    Input representations:
        Text tokens: (B, S).
        Decoder inputs: (B, T, 5).

    Intermediate representations:
        Encoder memory: (B, S, D).
        Decoder hidden states: (B, T, D).

    B denotes batch size, S denotes text sequence length,
    T denotes trajectory sequence length, and D denotes
    the configured model dimension.
    """

    def __init__(
        self,
        configuration: HandwritingModelConfiguration,
    ) -> None:
        """Initialize text encoding and trajectory decoding modules."""
        super().__init__()

        self.configuration = configuration

        self.text_embedding = nn.Embedding(
            num_embeddings=(
                configuration.vocabulary_size
            ),
            embedding_dim=(
                configuration.model_dimension
            ),
            padding_idx=(
                configuration.padding_token_id
            ),
        )

        self.embedding_scale = math.sqrt(
            configuration.model_dimension
        )

        self.text_positional_encoding = (
            SinusoidalPositionalEncoding(
                model_dimension=(
                    configuration.model_dimension
                ),
                maximum_sequence_length=(
                    configuration.maximum_text_length
                ),
                dropout_probability=(
                    configuration.dropout_probability
                ),
            )
        )

        self.trajectory_projection = nn.Linear(
            in_features=(
                configuration.decoder_input_features
            ),
            out_features=(
                configuration.model_dimension
            ),
        )

        self.trajectory_positional_encoding = (
            SinusoidalPositionalEncoding(
                model_dimension=(
                    configuration.model_dimension
                ),
                maximum_sequence_length=(
                    configuration.maximum_trajectory_length
                ),
                dropout_probability=(
                    configuration.dropout_probability
                ),
            )
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=configuration.model_dimension,
            nhead=configuration.attention_heads,
            dim_feedforward=(
                configuration.feedforward_dimension
            ),
            dropout=configuration.dropout_probability,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=configuration.encoder_layers,
            norm=nn.LayerNorm(
                configuration.model_dimension
            ),
            enable_nested_tensor=False,
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=configuration.model_dimension,
            nhead=configuration.attention_heads,
            dim_feedforward=(
                configuration.feedforward_dimension
            ),
            dropout=configuration.dropout_probability,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=configuration.decoder_layers,
            norm=nn.LayerNorm(
                configuration.model_dimension
            ),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize trainable model parameters independently.

        Matrix-valued Transformer and projection parameters use
        Xavier uniform initialization. Character embeddings use
        a normal distribution scaled by model dimension.

        Biases and normalization parameters retain their standard
        module initialization.
        """
        for module in (
            self.encoder,
            self.decoder,
            self.trajectory_projection,
        ):
            for parameter in module.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

        nn.init.normal_(
            self.text_embedding.weight,
            mean=0.0,
            std=(
                self.configuration.model_dimension
                ** -0.5
            ),
        )

        # Preserve a zero representation for the padding token.
        with torch.no_grad():
            self.text_embedding.weight[
                self.configuration.padding_token_id
            ].zero_()

    @staticmethod
    def validate_padding_mask(
        padding_mask: torch.Tensor,
        expected_shape: tuple[int, int],
        expected_device: torch.device,
        mask_name: str,
    ) -> None:
        """Validate the structure of a Boolean padding mask."""
        if (
            padding_mask.shape != expected_shape
            or padding_mask.dtype != torch.bool
        ):
            raise ValueError(
                f"{mask_name} must be a Boolean tensor "
                f"with shape {expected_shape}"
            )

        if padding_mask.device != expected_device:
            raise ValueError(
                f"{mask_name} must use the input tensor device"
            )

    def encode_text(
        self,
        text_tokens: torch.Tensor,
        text_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Construct contextual text representations.

        Args:
            text_tokens: Int64 token identifiers, shape (B, S).
            text_padding_mask: Boolean padding mask, shape (B, S).

        Returns:
            Encoder memory with shape (B, S, D).
        """
        if (
            text_tokens.ndim != 2
            or text_tokens.dtype != torch.int64
        ):
            raise ValueError(
                "Text tokens must be a two-dimensional Int64 tensor"
            )

        batch_size, sequence_length = text_tokens.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError(
                "Text input must contain samples and tokens"
            )

        if (
            sequence_length
            > self.configuration.maximum_text_length
        ):
            raise ValueError(
                "Text sequence exceeds model capacity"
            )

        self.validate_padding_mask(
            padding_mask=text_padding_mask,
            expected_shape=(
                batch_size,
                sequence_length,
            ),
            expected_device=text_tokens.device,
            mask_name="Text padding mask",
        )

        # Shape: (B, S, D).
        text_representations = (
            self.text_embedding(text_tokens)
            * self.embedding_scale
        )

        text_representations = (
            self.text_positional_encoding(
                text_representations
            )
        )

        encoder_memory = self.encoder(
            src=text_representations,
            src_key_padding_mask=text_padding_mask,
        )

        return encoder_memory

    def decode_trajectory(
        self,
        decoder_inputs: torch.Tensor,
        encoder_memory: torch.Tensor,
        text_padding_mask: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
        character_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Construct causal, text-conditioned trajectory representations.

        Args:
            decoder_inputs: Preceding trajectory features,
                shape (B, T, 5).
            encoder_memory: Encoded text, shape (B, S, D).
            text_padding_mask: Boolean memory mask, shape (B, S).
            trajectory_padding_mask: Boolean decoder mask,
                shape (B, T).
            character_positions: Optional Int64 encoder token positions
                associated with trajectory targets, shape (B, T).
                When omitted, baseline text conditioning is used.

        Returns:
            Decoder hidden states with shape (B, T, D).
        """
        if (
            decoder_inputs.ndim != 3
            or decoder_inputs.shape[-1]
            != self.configuration.decoder_input_features
            or not decoder_inputs.is_floating_point()
        ):
            raise ValueError(
                "Decoder inputs must be floating-point tensors "
                "with the configured feature dimension"
            )

        batch_size, sequence_length, _ = (
            decoder_inputs.shape
        )

        if batch_size == 0 or sequence_length == 0:
            raise ValueError(
                "Decoder input must contain samples and positions"
            )

        if (
            sequence_length
            > self.configuration.maximum_trajectory_length
        ):
            raise ValueError(
                "Decoder sequence exceeds model capacity"
            )

        if (
            encoder_memory.ndim != 3
            or encoder_memory.shape[0] != batch_size
            or encoder_memory.shape[1] == 0
            or encoder_memory.shape[-1]
            != self.configuration.model_dimension
        ):
            raise ValueError(
                "Encoder memory dimensions are incompatible"
            )

        if (
            encoder_memory.device
            != decoder_inputs.device
        ):
            raise ValueError(
                "Encoder memory and decoder inputs "
                "must use the same device"
            )

        self.validate_padding_mask(
            padding_mask=text_padding_mask,
            expected_shape=(
                batch_size,
                encoder_memory.shape[1],
            ),
            expected_device=decoder_inputs.device,
            mask_name="Text padding mask",
        )

        self.validate_padding_mask(
            padding_mask=trajectory_padding_mask,
            expected_shape=(
                batch_size,
                sequence_length,
            ),
            expected_device=decoder_inputs.device,
            mask_name="Trajectory padding mask",
        )

        causal_mask = create_causal_attention_mask(
            sequence_length=sequence_length,
            device=decoder_inputs.device,
        )

        # Shape: (B, T, D).
        trajectory_representations = (
            self.trajectory_projection(
                decoder_inputs
            )
        )

        # Explicitly condition each trajectory position on the
        # contextual representation of its associated character.
        if character_positions is not None:
            if (
                character_positions.shape
                != (batch_size, sequence_length)
                or character_positions.dtype != torch.int64
                or character_positions.device
                != decoder_inputs.device
            ):
                raise ValueError(
                    "Character positions must be Int64 tensors "
                    "matching the decoder sequence dimensions"
                )

            character_representations = torch.gather(
                encoder_memory,
                dim=1,
                index=character_positions.unsqueeze(-1).expand(
                    -1,
                    -1,
                    self.configuration.model_dimension,
                ),
            )

            # Padded trajectory positions do not correspond
            # to drawable characters.
            character_representations = (
                character_representations.masked_fill(
                    trajectory_padding_mask.unsqueeze(-1),
                    0.0,
                )
            )

            trajectory_representations = (
                trajectory_representations
                + character_representations
            )

        trajectory_representations = (
            self.trajectory_positional_encoding(
                trajectory_representations
            )
        )

        decoder_hidden_states = self.decoder(
            tgt=trajectory_representations,
            memory=encoder_memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=(
                trajectory_padding_mask
            ),
            memory_key_padding_mask=(
                text_padding_mask
            ),
        )

        return decoder_hidden_states

    def forward(
        self,
        text_tokens: torch.Tensor,
        decoder_inputs: torch.Tensor,
        text_padding_mask: torch.Tensor,
        trajectory_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Execute conditional text encoding and trajectory decoding.

        Returns:
            Text-conditioned decoder representations
            with shape (B, T, D).
        """
        encoder_memory = self.encode_text(
            text_tokens=text_tokens,
            text_padding_mask=text_padding_mask,
        )

        return self.decode_trajectory(
            decoder_inputs=decoder_inputs,
            encoder_memory=encoder_memory,
            text_padding_mask=text_padding_mask,
            trajectory_padding_mask=(
                trajectory_padding_mask
            ),
        )
