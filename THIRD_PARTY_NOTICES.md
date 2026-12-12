# TACE-OAM-L

The optional parent encoder uses [TACE by Zemin Xu](https://github.com/xvzemin/tace/tree/81f65a4c188bd09cec8d1419388f7afdcc1b6fd0) under its [MIT license](https://github.com/xvzemin/tace/blob/81f65a4c188bd09cec8d1419388f7afdcc1b6fd0/LICENSE.md). The [TACE-OAM-L foundation weights](https://huggingface.co/xvzemin/tace-foundations/tree/aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9) are distributed separately by xvzemin under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pusher takes the pretrained representation before the property readout and adds its own phonon adapter and velocity network.

# DiffCSP

The frozen species embedding in `models/flow.pt` originates from the DiffCSP MP-20 checkpoint. Its upstream MIT license follows.

MIT License

Copyright (c) 2023 Rui Jiao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
