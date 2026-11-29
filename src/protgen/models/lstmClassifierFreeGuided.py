from torch import nn, cat, full, log_softmax


class ClassifierFreeGuided(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, vocab_size, layers, families):
        super().__init__()

        #Embedding of tokens
        self.padding_value = 0
        self.vocab_size = len(vocab_size)
        self.hidden_dim = hidden_dim
        #The null class is indexed after the families
        self.null_class = len(families)
        self.embedding = nn.Embedding(self.vocab_size, embedding_dim)
        self.target_embeddings = nn.Embedding(self.null_class + 1, embedding_dim)
        self.rnn = nn.LSTM(input_size=2*embedding_dim, hidden_size=hidden_dim, batch_first=True, num_layers=layers)
        self.out = nn.Linear(hidden_dim, self.vocab_size)


    def forward(self, token_ids, target_class):
        token_ids = token_ids.to(next(self.parameters()).device)
        target_class = target_class.to(next(self.parameters()).device)
        target_class = target_class.unsqueeze(1).expand(-1, token_ids.size(1))
        vocab_embeddings = self.embedding(token_ids)
        target_embeddings = self.target_embeddings(target_class)
        embeddings = cat((vocab_embeddings, target_embeddings), dim=2)
        hidden_state, _ = self.rnn(embeddings)
        return self.out(hidden_state)

    def evaluate(self, token_ids, target_class, w):
        null_set = full(target_class.shape, self.null_class)

        unconditional = self.forward(token_ids=token_ids, target_class=null_set)
        conditional = self.forward(token_ids=token_ids, target_class=target_class)
        log_p_tilde = (1 + w) * log_softmax(conditional, dim=-1) - w * log_softmax(unconditional, dim=-1)
        return log_p_tilde
