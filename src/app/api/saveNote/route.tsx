import { db } from "@/lib/db";
import { $notes } from "@/lib/db/schema";
import { auth } from "@clerk/nextjs/server";
import { and, eq } from "drizzle-orm";
import { NextResponse } from "next/server";

export async function POST(req: Request) {
    try {
        const { userId } = await auth();
        if (!userId) {
            return new NextResponse("Unauthorized", { status: 401 });
        }

        const { notesId, editorState } = await req.json();
        if (!notesId || !editorState) {
            return new NextResponse("Missing editorState or notesId", { status: 400 });
        }

        const id = parseInt(notesId);
        if (Number.isNaN(id)) {
            return new NextResponse("Invalid notesId", { status: 400 });
        }

        const notes = await db.select().from($notes).where(
            and(
                eq($notes.id, id),
                eq($notes.userId, userId)
            )
        );

        if (notes.length !== 1) {
            return new NextResponse("Not found", { status: 404 });
        }

        if (notes[0].editorState !== editorState) {
            await db.update($notes).set({
                editorState
            }).where(
                and(
                    eq($notes.id, id),
                    eq($notes.userId, userId)
                )
            );
        }

        return new NextResponse("Success!", { status: 200 });
    } catch (error) {
        console.error(error);
        return new NextResponse("Internal Server Error", { status: 500 });
    }
}
