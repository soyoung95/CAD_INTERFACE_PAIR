# Fixed Model Pipeline

```text
Raw face UV grids [Nf, 10, 10, 7]
Raw edge U grids  [Ne, 10, 6]
             │
             ├─ Face 2D CNN
             └─ Edge 1D CNN
                      ↓
          Shared Siamese GATv2
             Part A / Part B
                      ↓
     Bidirectional Cross-Attention
                      ↓
      Explicit Global Mean Graph Pooling
                      ↓
 [zA, zB, |zA-zB|, zA⊙zB] graph representation
                      │
                      ├─────────────────────────────┐
                      │                             │
                      │ Face–Face distance          │
                      │ Edge–Edge distance          │
                      │ Normal alignment            │
                      │ Tangent alignment           │
                      │ Within-assembly rank        │
                      │          ↓                  │
                      │     Auxiliary MLP           │
                      │                             │
                      └──────── Feature Fusion ─────┘
                                      ↓
                                MLP Classifier
                                      ↓
                           Joint compatibility score
                                      ↓
                            Candidate pair ranking
```

The default training configuration always enables every block in this pipeline.
