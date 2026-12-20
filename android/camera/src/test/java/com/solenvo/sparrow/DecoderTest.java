package com.solenvo.sparrow;

import static org.junit.Assert.*;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;

import org.junit.Test;

public final class DecoderTest {
    @Test public void oddPaddingAndIndependentScalesRoundTrip() {
        var g = new Decoder.Layout(1280, 715, 416, 416);
        assertEquals(92, g.top);
        assertEquals(232, g.scaledHeight);
        assertEquals(715, g.y(324), 0.001);
        assertEquals(1280, g.x(416), 0.001);
        var portrait = new Decoder.Layout(373, 800, 512, 288);
        assertEquals(189, portrait.left);
        assertEquals(373, portrait.x(323), 0.001);
    }

    @Test public void sameClassSuppressionKeepsFirstTieAndOtherClasses() {
        var decoder = new Decoder(new String[]{"person", "board"}, 4, 32, 32, 0);
        var g = new Decoder.Layout(32, 32, 32, 32);
        var results = decoder.decode(g, .45f,
                FloatBuffer.wrap(new float[]{-2,0,20,20, 1,1,20,20, 1,1,20,20, 25,25,40,40}),
                FloatBuffer.wrap(new float[]{.9f,.2f, .9f,.3f, .01f,.8f, .45f,.1f}), null, null);
        assertEquals(3, results.size());
        assertEquals(0, results.get(0).left, 0);
        assertEquals("board", results.get(1).label);
        assertEquals(32, results.get(2).bottom, 0);
        assertNull(results.get(2).mask);
    }

    @Test public void invalidBoxesAndScoresAreRejected() {
        var decoder = new Decoder(new String[]{"person"}, 5, 32, 32, 0);
        var results = decoder.decode(new Decoder.Layout(32, 32, 32, 32), .5f,
                FloatBuffer.wrap(new float[]{Float.NEGATIVE_INFINITY,0,4,4, 7,7,7,8, 0,0,4,4, 0,0,4,4, 0,0,4,4}),
                FloatBuffer.wrap(new float[]{.9f,.9f,Float.NaN,1.1f,.49f}), null, null);
        assertTrue(results.isEmpty());
    }

    @Test public void croppedMaskReadsPlanesAndSurvivesReuse() {
        var decoder = new Decoder(new String[]{"person"}, 1, 32, 32, 2);
        var g = new Decoder.Layout(32, 32, 32, 32);
        var proto = FloatBuffer.allocate(128);
        proto.put(18, 1).put(64 + 18, 2);
        var weights = FloatBuffer.wrap(new float[]{-2, 3});
        var box = FloatBuffer.wrap(new float[]{8, 8, 16, 16});
        var score = FloatBuffer.wrap(new float[]{.95f});
        Detection.Mask first = decoder.decode(g, .5f, box, score, weights, proto).get(0).mask;
        assertEquals(4, first.width);
        assertEquals(4, first.top, 0);
        assertEquals(.982, first.probabilities[5], .001);
        proto.put(18, 8);
        var second = decoder.decode(g, .5f, box, score, weights, proto).get(0).mask;
        assertTrue(second.probabilities[5] < .01f);
        assertEquals(.982, first.probabilities[5], .001);
    }

    @Test public void cameraRowsCanHavePaddingExceptOnLastRow() {
        var pixels = ByteBuffer.wrap(new byte[]{1,2,3,4,0,0,5,6,7,8});
        var target = ByteBuffer.allocate(8);
        SparrowCamera.copyRows(pixels, target, 4, 2, 6);
        assertArrayEquals(new byte[]{1,2,3,4,5,6,7,8}, target.array());
    }

    @Test public void onlyCloseSameClassCandidatesVoteOnMasks() {
        var decoder = new Decoder(new String[]{"person", "board"}, 5, 32, 32, 1);
        var box = FloatBuffer.wrap(new float[]{
                0,0,20,20, 1,0,20,20, 0,0,20,20, 4,0,24,20, 0,0,20,20});
        var scores = FloatBuffer.wrap(new float[]{1,0, .5f,0, 0,.8f, .8f,0, .4f,0});
        var coeff = FloatBuffer.wrap(new float[]{1,-4,9,9,9});
        var proto = FloatBuffer.allocate(64).put(0, 1);
        var image = new Decoder.Layout(32, 32, 32, 32);
        var items = decoder.decode(image, .45f, box, scores, coeff, proto);
        assertEquals(2, items.size());
        // The two close person proposals have weights 1 and 0.25, giving logit zero.
        assertEquals(.5f, items.get(0).mask.probabilities[0], .0001f);
        assertTrue(items.get(1).mask.probabilities[0] > .99f);
        var boxes = decoder.decode(image, .45f, box, scores, null, null);
        assertEquals(items.size(), boxes.size());
        assertEquals(items.get(0).right, boxes.get(0).right, 0);
        assertNull(boxes.get(0).mask);
    }

    @Test public void refinedRowsKeepTheirCoefficientIndexAndRejectInvalidClasses() {
        var decoder = new Decoder(new String[]{"person", "board"}, 0, 32, 32, 1);
        var rows = FloatBuffer.wrap(new float[]{
                1,1,16,16, 1,-1, 1,1,16,16, 1,.5f, 1,1,16,16, 1,2,
                1,1,16,16, .6f,0, 1,1,16,16, .9f,1});
        var items = decoder.decodeRefined(new Decoder.Layout(32, 32, 32, 32), .45f, rows,
                FloatBuffer.wrap(new float[]{0,0,0,-8,8}), FloatBuffer.allocate(64).put(0, 1));
        assertEquals(1, items.size());
        assertEquals("board", items.get(0).label);
        assertTrue(items.get(0).mask.probabilities[0] > .99f);
    }

    @Test public void probabilityAtPixelCentersAndOuterBoundary() {
        var m = new Detection.Mask(2, 2, 2, 0, 10, 8, new float[]{0, 1, 0, 0});
        assertEquals(1, m.probabilityAt(8, 2), 0);
        assertEquals(.25f, m.probabilityAt(6, 4), 0);
        assertEquals(1, m.probabilityAt(9.9f, .5f), 0);
        assertEquals(0, m.probabilityAt(10, .5f), 0);
    }
}
