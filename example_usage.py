import torch
from captioner.model import EncoderCNN, DecoderRNN
from captioner.infer import generate_caption
from captioner.vocab import Vocabulary

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

vocab = Vocabulary()
for word in ['<pad>', '<start>', '<end>', '<unk>', 'a', 'man', 'with', 'hat']:
    vocab.add_word(word)

encoder = EncoderCNN(embed_size=256).to(device)
decoder = DecoderRNN(embed_size=256, hidden_size=512, vocab_size=len(vocab)).to(device)

encoder.eval()
decoder.eval()

caption = generate_caption('sample.jpg', encoder, decoder, vocab, device)
print("Generated Caption:", caption)
