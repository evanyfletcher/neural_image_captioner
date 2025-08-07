import torch
from .model import EncoderCNN, DecoderRNN
from .utils import load_image, get_default_transform

def generate_caption(image_path, encoder, decoder, vocab, device):
    transform = get_default_transform()
    image = load_image(image_path, transform).to(device)
    feature = encoder(image)
    sampled_ids = []
    inputs = feature.unsqueeze(1)
    states = None

    for _ in range(20):
        hiddens, states = decoder.lstm(inputs, states)
        outputs = decoder.linear(hiddens.squeeze(1))
        _, predicted = outputs.max(1)
        sampled_ids.append(predicted.item())
        inputs = decoder.embed(predicted).unsqueeze(1)
        if vocab.idx2word[predicted.item()] == '<end>':
            break

    sampled_caption = [vocab.idx2word[word_id] for word_id in sampled_ids]
    return ' '.join(sampled_caption)
