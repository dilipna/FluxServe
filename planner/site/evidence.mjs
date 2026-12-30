export default {
  "batches": {
    "4xshort": {
      "torch": {
        "low": 2.516,
        "mid": 2.532,
        "high": 3.108,
        "tokens": 422
      },
      "cuda": {
        "low": 1.268,
        "mid": 1.301,
        "high": 1.35,
        "tokens": 422
      }
    },
    "4x2000": {
      "torch": {
        "low": 2.027,
        "mid": 2.253,
        "high": 2.993,
        "tokens": 52
      },
      "cuda": {
        "low": 1.333,
        "mid": 1.416,
        "high": 1.458,
        "tokens": 52
      }
    },
    "1x2000": {
      "torch": {
        "low": 0.658,
        "mid": 0.743,
        "high": 0.744,
        "tokens": 13
      },
      "cuda": {
        "low": 0.355,
        "mid": 0.355,
        "high": 0.358,
        "tokens": 13
      }
    }
  },
  "arrivals": {
    "768": {
      "streams": 1,
      "policies": {
        "full": [
          162.6,
          122.6
        ],
        "fixed128": [
          73.8,
          262.3
        ],
        "fixed256": [
          90.3,
          172.5
        ],
        "fixed512": [
          101.5,
          143.4
        ],
        "adaptive": [
          83.8,
          189.2
        ]
      }
    },
    "1792": {
      "streams": 3,
      "policies": {
        "full": [
          311.6,
          268.1
        ],
        "fixed128": [
          88.1,
          727.2
        ],
        "fixed256": [
          103.8,
          466.4
        ],
        "fixed512": [
          109.1,
          369.0
        ],
        "adaptive": [
          101.7,
          468.3
        ]
      }
    },
    "1024": {
      "streams": 2,
      "policies": {
        "full": [
          185.7,
          148.8
        ],
        "fixed128": [
          68.9,
          372.9
        ],
        "fixed256": [
          86.8,
          248.5
        ],
        "fixed512": [
          130.4,
          184.7
        ],
        "adaptive": [
          82.3,
          267.8
        ]
      }
    },
    "2048": {
      "streams": 3,
      "policies": {
        "full": [
          346.7,
          298.3
        ],
        "fixed128": [
          93.1,
          845.6
        ],
        "fixed256": [
          109.2,
          544.7
        ],
        "fixed512": [
          148.6,
          412.7
        ],
        "adaptive": [
          88.1,
          537.4
        ]
      }
    }
  }
};
